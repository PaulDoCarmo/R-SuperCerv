import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Dataset
import SimpleITK as sitk
import yaml
import math
import random
import pdb
from training import augmentation
import os
import yaml
import time
import sys
import pandas as pd
import json

import  importlib
from pathlib import Path


DEBUG_OUTPUT_ROOT = os.environ.get("RSUPER_DEBUG_ROOT", os.path.join(os.environ.get("RSUPER_DATA", "."), "debug"))


def normalize_no_lesion(col: pd.Series) -> pd.Series:
    """Return a boolean Series where True = healthy (no lesion), False = not healthy."""
    if pd.api.types.is_bool_dtype(col):
        return col

    # Numeric path first (handles ints/floats AND numeric-looking strings)
    num = pd.to_numeric(col, errors='coerce')
    has_num = num.notna()
    out = pd.Series(False, index=col.index)  # default False (not healthy)
    out[has_num] = num[has_num].eq(1)

    # Textual path for the rest
    txt = col[~has_num].astype(str).str.strip().str.lower()
    true_tokens  = {'1', '1.0', 'true', 't', 'yes', 'y'}
    false_tokens = {'0', '0.0', 'false', 'f', 'no', 'n', '', 'nan', 'none', 'null'}

    out.loc[~has_num & txt.isin(true_tokens)]  = True
    out.loc[~has_num & txt.isin(false_tokens)] = False
    # anything else remains False

    return out

def _list_case_ids(root):
    """Liste les IDs de cas d'un dossier npz/npy R-Super, sans supposer de prefixe 'BDMAP'.
    Un ID est un stem X tel que X{.npz|.npy} ET X_gt{.npz|.npy} existent tous les deux.
    (Notre pipeline ICH nomme <ID>.npz + <ID>_gt.npz avec un ID arbitraire.)"""
    if root is None or not os.path.isdir(root):
        return []
    files = set(os.listdir(root))
    ids = set()
    for f in files:
        for ext in ('.npz', '.npy'):
            if f.endswith('_gt' + ext):
                stem = f[:-len('_gt' + ext)]
                if (stem + '.npz') in files or (stem + '.npy') in files:
                    ids.add(stem)
                break
    return sorted(ids)


def clean_ufo(reports, annotated_tumors, limit_healthy=True):
    """
    ICH (stage 2) : filtre les rapports. On garde :
      - les cas sains (no lesion == True) ;
      - les cas avec >=1 lesion dont TOUTES les lesions ont une taille CONNUE
        (Unknow Tumor Size == 'no', -> volume calculable) ET une region MAPPEE
        (Standardized Location != 'UNMAPPED', -> chosen_segment_mask construisible).
    Un cas est JETE si une seule de ses lesions viole ces deux conditions : c'est le
    meme principe que R-Super (on ne peut pas superviser un volume/une region inconnus).
    Difference avec R-Super : PAS de contrainte gauche/droite (les masques de structures
    cerebrales TotalSegmentator ne sont pas splittes L/R -> organs_need_lr supprime).
    Nos metadonnees (report_to_rsuper_metadata.py) n'ont pas de colonne 'Tumor Size (mm)' ;
    on s'appuie sur 'Unknow Tumor Size' + 'volume_mm3' + 'Standardized Location'.
    """
    print(f'Number of BDMAP ID input: {reports["BDMAP_ID"].nunique()}')

    # 1) ne garder que les lesions des organes consideres (brain) ou les cas sains
    healthy = normalize_no_lesion(reports['no lesion'])
    reports = reports[reports['Standardized Organ'].isin(annotated_tumors) | healthy]
    print(f'Number of BDMAP ID after dropping tumors not considered here: {reports["BDMAP_ID"].nunique()}')

    # 2) jeter tout cas dont une lesion est inexploitable (taille inconnue OU region non mappee)
    healthy = normalize_no_lesion(reports['no lesion'])
    tumor_rows = ~healthy
    unknown_size = reports['Unknow Tumor Size'].astype(str).str.strip().str.lower().ne('no')
    loc = reports['Standardized Location'].astype(str).str.strip()
    bad_loc = loc.isin(['UNMAPPED', 'nan', 'u', ''])
    bad_ids = reports.loc[tumor_rows & (unknown_size | bad_loc), 'BDMAP_ID'].unique()
    reports = reports[~reports['BDMAP_ID'].isin(bad_ids)]
    print(f'Number of BDMAP ID after removing unusable lesions (unknown size / unmapped region): {reports["BDMAP_ID"].nunique()}')

    # 3) comptage par organe + cas sains
    interest = {}
    for organ in annotated_tumors:
        sub = reports[(reports['Standardized Organ'] == organ) & (~normalize_no_lesion(reports['no lesion']))]
        interest[organ] = sub
        print('Number of useful cases for %s: %s' % (organ, sub['BDMAP_ID'].nunique()))

    interest['healthy'] = reports[normalize_no_lesion(reports['no lesion'])]
    if limit_healthy:
        # limiter les cas sains au maximum de cas-tumeur disponibles (equilibrage)
        max_tumor_cases = max([v['BDMAP_ID'].nunique() for k, v in interest.items() if k != 'healthy'] + [0])
        if max_tumor_cases > 0 and interest['healthy']['BDMAP_ID'].nunique() > max_tumor_cases:
            keep = (interest['healthy']['BDMAP_ID'].drop_duplicates()
                    .sample(n=max_tumor_cases, random_state=42))
            interest['healthy'] = interest['healthy'][interest['healthy']['BDMAP_ID'].isin(keep)]
    print('Number of healthy cases:', interest['healthy']['BDMAP_ID'].nunique())

    tumors_per_type = {k: v['BDMAP_ID'].unique().tolist() for k, v in interest.items()}
    ids_of_interest = pd.concat(interest.values()).drop_duplicates()['BDMAP_ID'].unique().tolist()
    print('Total number of useful cases:', len(ids_of_interest))

    reports = reports[reports['BDMAP_ID'].isin(ids_of_interest)]
    return reports, ids_of_interest, tumors_per_type

class ICHReportsDataset(Dataset):
    def __init__(self, args, mode='train', seed=0, all_train=False,
                crop_on_tumor=True,
                 save_destination=None,  
                 load_augmented=False,
                 gigantic_length=True,
                 save_augmented=False,
                 tumor_classes=['brain'],
                 balance_supervision=True,
                 UFO_only=False,
                 Atlas_only=False):    
        super(ICHReportsDataset, self).__init__()
        print('Tumor classes:', tumor_classes, flush=True, file=sys.stderr)
        
        self.mode = mode
        self.args = args
        # Flag rapport IVH par SCAN (loss de présence). {cid: 0/1} ; vide => loss inactive.
        # y_ivh de l'item : flag si item-rapport connu, -1 sinon (masque/atlas -> ignoré par la loss).
        self.ivh_flags = {}
        if getattr(args, 'ivh_flags', None):
            _fl = pd.read_csv(args.ivh_flags)
            self.ivh_flags = dict(zip(_fl['BDMAP_ID'].astype(str), _fl['y_ivh'].astype(int)))
        # volume IVH ORACLE (mL) par cas _0 (depuis le masque) -> cible du size-loss oracle.
        self.ivh_oracle = {}
        if getattr(args, 'ivh_size_oracle', None):
            _ov = pd.read_csv(args.ivh_size_oracle)
            self.ivh_oracle = dict(zip(_ov['BDMAP_ID'].astype(str), _ov['ivh_ml'].astype(float)))
        # bornes REPORT-ONLY (a,b en mL) par cas -> size-loss à bornes explicites (floor/tiered).
        self.ivh_bounds = {}
        if getattr(args, 'ivh_bounds_table', None):
            _bd = pd.read_csv(args.ivh_bounds_table)
            self.ivh_bounds = {str(r.BDMAP_ID): (float(r.a_ml), float(r.b_ml)) for r in _bd.itertuples()}
        self.load_augmented = load_augmented
        self.save_counter = 0 
        self.save_destination = save_destination
        self.gigantic_length=gigantic_length
        self.save_augmented = save_augmented
        self.tumor_class_names = tumor_classes
        self.reports = pd.read_csv(args.reports)
        if 'BDMAP ID' in self.reports.columns:
            self.reports = self.reports.rename(columns={'BDMAP ID':'BDMAP_ID'})
        print('Reports loaded from:', args.reports, flush=True, file=sys.stderr)
        print('Number of reports:', len(self.reports), flush=True, file=sys.stderr)
        self.tumor_classes=tumor_classes
        self.zero_masks={}
        assert mode in ['train', 'test']
        self.counter=0

        # data_root = dataset-MASQUES (Atlas ICH : CT + lesion per-voxel)
        # UFO_root  = dataset-RAPPORTS (CT + structures, PAS de lesion per-voxel)
        atlas_name_list = _list_case_ids(args.data_root)
        img_name_list_UFO = _list_case_ids(args.UFO_root)

        # IDs des cas-rapports (= stems npz, ils correspondent a BDMAP_ID des metadonnees)
        ids = list(img_name_list_UFO)
        print('NUMBER OF UFO IDs img_name_list_UFO:', len(ids), flush=True, file=sys.stderr)

        if args.ucsf_ids is not None:
            cases = pd.read_csv(args.ucsf_ids)
            if 'BDMAP ID' in cases.columns:
                cases = cases.rename(columns={'BDMAP ID':'BDMAP_ID'})
            cases = cases['BDMAP_ID'].tolist()
            ids = [case for case in ids if case in cases]
            #filter out img_name_list_UFO
            img_name_list_UFO = [case for case in img_name_list_UFO if case in cases]
            
        print()
        print('NUMBER OF SELECTED UFO IDs:', len(ids), flush=True, file=sys.stderr)
        print('NUMBER OF SELECTED UFO IMAGES:', len(img_name_list_UFO), flush=True, file=sys.stderr)
        print()

        self.reports = self.reports[self.reports['BDMAP_ID'].isin(ids)]
        self.reports, ids, tumors_per_type = clean_ufo(self.reports,tumor_classes)
        print('Number of reports after filtering:', len(self.reports), flush=True, file=sys.stderr)
        #use ids to filter img_name_list and img_name_list_UFO
        img_name_list_UFO = [case for case in img_name_list_UFO \
            if case.replace('_0000.nii.gz','').replace('.nii.gz','') in ids]
        

        if mode == 'train' and balance_supervision is True:
            if len(atlas_name_list)>len(img_name_list_UFO):
                diff = len(atlas_name_list) - len(img_name_list_UFO)
                #randomly select some from ufo
                sampled_items = random.choices(img_name_list_UFO, k=diff)
                img_name_list_UFO = img_name_list_UFO + sampled_items
            elif len(img_name_list_UFO)>len(atlas_name_list):
                #randomly select some from atlas
                diff = len(img_name_list_UFO) - len(atlas_name_list)
                sampled_items = random.choices(atlas_name_list, k=diff)
                atlas_name_list = atlas_name_list + sampled_items


        #concatenate the two lists 
        if UFO_only and Atlas_only:
            raise ValueError('You cannot use both UFO_only and Atlas_only at the same time. Please choose one or the other.')
        if UFO_only:
            img_name_list = img_name_list_UFO
            atlas_name_list = []
            print('Using only UFO images:', flush=True, file=sys.stderr)
        elif Atlas_only:
            img_name_list = atlas_name_list
            img_name_list_UFO = []
            print('Using only Atlas images:', flush=True, file=sys.stderr)
        else:
            img_name_list = atlas_name_list + img_name_list_UFO
        random.Random(seed).shuffle(img_name_list)

        self.tumor_annotated_seg = {}



        if not all_train:
            length = len(img_name_list)
            test_name_list = img_name_list[:min(200, length//10)]
            train_name_list = list(set(img_name_list) - set(test_name_list))
        else:
            train_name_list = img_name_list
            test_name_list = None
        
        if mode == 'train':
            img_name_list = train_name_list
        else:
            img_name_list = test_name_list

        #print(img_name_list)
        #print('Start loading %s data'%self.mode)

        self.img_list = []
        self.lab_list = []
        self.spacing_list = []

        self.UFO_paths=[]
        self.Atlas_paths=[]

        for name in img_name_list:
                
            img_name = name + '.npy'
            lab_name = name + '_gt.npy'

            if name in atlas_name_list:
                img_path = os.path.join(args.data_root, img_name)
                lab_path = os.path.join(args.data_root, lab_name)

                #npy or npz?
                if not os.path.exists(img_path):
                    img_path = img_path.replace('.npy','.npz')
                    lab_path = lab_path.replace('.npy','.npz')
                if not os.path.exists(img_path):
                    raise ValueError('Image %s not found in npy nor npz'%img_path)

                self.Atlas_paths.append(img_path)
                self.tumor_annotated_seg[img_path] = True
            elif name in img_name_list_UFO:
                img_path = os.path.join(args.UFO_root, img_name)
                lab_path = os.path.join(args.UFO_root, lab_name)

                #npy or npz?
                if not os.path.exists(img_path):
                    img_path = img_path.replace('.npy','.npz')
                    lab_path = lab_path.replace('.npy','.npz')
                if not os.path.exists(img_path):
                    raise ValueError('Image %s not found in npy nor npz'%img_path)

                self.UFO_paths.append(img_path)
                self.tumor_annotated_seg[img_path] = False
            else:
                raise ValueError('Image %s not in any of the two lists'%name)

            spacing = np.array((1.0, 1.0, 1.0)).tolist()
            self.spacing_list.append(spacing[::-1])  # itk axis order is inverse of numpy axis order

            self.img_list.append(img_path)
            self.lab_list.append(lab_path)
            
        self.crop_on_tumor = crop_on_tumor
        
        with open(os.path.join(args.data_root, 'list', 'label_names.yaml'), 'r') as f:
            classes = yaml.load(f, Loader=yaml.SafeLoader)
            #sort--we sorted when saving in nii2npy.py
            classes = sorted(classes)
            print('Classes list loaded from %s'%f, flush=True, file=sys.stderr)
            print('Classes:', classes, flush=True, file=sys.stderr)
            print('Number of Classes:', len(classes), flush=True, file=sys.stderr)

        with open(os.path.join(args.UFO_root, 'list', 'label_names.yaml'), 'r') as f:
            classes_UFO = yaml.load(f, Loader=yaml.SafeLoader)
            #sort--we sorted when saving in nii2npy.py
            classes_UFO = sorted(classes_UFO)
            
        for c in classes_UFO:
            # Exception : 'ich_lesion' est autorise pour l'experience d'ANCRE (pseudo-masque
            # ICH par intensite fourni comme label per-voxel = terme H de Kervadec).
            if c.lower() == 'ich_lesion':
                continue
            if 'lesion' in c.lower() or ' tumor' in c.lower() or ' mass' in c.lower() or 'cyst' in c.lower() or 'pdac' in c.lower() or 'pnet' in c.lower():
                raise ValueError('UFO classes should not contain tumor or lesion classe. our assumption is that the UFO data does not have lesions annotated per voxel. Classes found:', classes_UFO)

        self.classes = classes
        self.classes_UFO = classes_UFO
        self.num_classes = len(classes)
        self.num_classes_UFO = len(classes_UFO)

        #print('Classes:')
        #for i, c in enumerate(classes):
            #print(i, c)
        #print('Classes UFO:')
        #for i, c in enumerate(classes_UFO):
            #print(i, c)
            #raise ValueError('Classes UFO are:', classes_UFO)

        if self.crop_on_tumor:
            lesion_classes = []
            for i, c in enumerate(classes):
                if 'lesion' in c.lower():
                    region = c.lower().replace('_lesion', '').replace('pancreatic', 'pancreas')
                    # ICH : 'ich_lesion' -> la lesion appartient au 'brain'.
                    if region in tumor_classes or ('brain' in tumor_classes):
                        lesion_classes.append(i)
            self.lesion_classes = lesion_classes
            print('Lesion classes:', lesion_classes)

        self.saved_count = 0  # Reset the saved count on instantiation
        #print('Load done, length of dataset:', len(self.img_list))

        #check if all ids are in the reports
        # Convert IDs from the DataFrame to a set for faster lookup
        report_ids = set(self.reports['BDMAP_ID'].values)
        # Find IDs not present in the DataFrame
        missing_ids = [id for id in ids if id not in report_ids]
        # Raise an error if there are missing IDs
        if missing_ids:
            raise ValueError(f"IDs not in reports: {missing_ids}. Length of reports: {len(self.reports)}, number of missing ids: {len(missing_ids)}")



        if args.model_genesis_pretrain:
            # 1) Find MedFormer/ (it’s four levels up from this file):
            medformer_root = Path(__file__).resolve().parents[4]
            if not medformer_root.joinpath("baselines").is_dir():
                raise ImportError(f"Cannot find baselines/ under {medformer_root}")
            # 2) Ensure Python will search there
            if str(medformer_root) not in sys.path:
                sys.path.insert(0, str(medformer_root))
            # 3) Import the utils module and bind your method
            mg = importlib.import_module("baselines.model_genesis.utils")
            self.generate_pair = mg.generate_one_pair
        else:
            self.generate_pair = None
            
            
        if UFO_only:
            # la liste UFO peut inclure des cas Atlas (si Atlas est le dataset-graine) -> les retirer
            tmp=[]
            atlas_ids = _list_case_ids(args.data_root)
            for filename in self.img_list:
                base = os.path.basename(filename)
                if not any(a in base for a in atlas_ids):
                    tmp.append(filename)
            print('Removed cases:', len(self.img_list)-len(tmp),flush=True)
            print('Remaining cases:', len(tmp),flush=True)
            self.img_list = tmp

        if Atlas_only:
            tmp=[]
            ufo_ids = _list_case_ids(args.UFO_root)
            for filename in self.img_list:
                base = os.path.basename(filename)
                if not any(u in base for u in ufo_ids):
                    tmp.append(filename)
            print('Removed cases:', len(self.img_list)-len(tmp),flush=True)
            print('Remaining cases:', len(tmp),flush=True)
            self.img_list = tmp
            
        print(f'Number of images in {self.mode} set:', len(self.img_list), flush=True, file=sys.stderr)
        
    def read_report(self, idx):
        # ID = stem du npz (<ID>.npz / <ID>_gt.npz), sans supposer de prefixe 'BDMAP'.
        id = os.path.basename(self.img_list[idx])
        for suf in ('_gt.npz', '_gt.npy', '.npz', '.npy'):
            if id.endswith(suf):
                id = id[:-len(suf)]
                break
        if id not in self.reports['BDMAP_ID'].values:
            #print('ID is: ',id)
            raise ValueError('ID is not in the reports:', id, 'Length of reports:', len(self.reports))
            return None #no tumor
        else:
            tumors=self.reports[self.reports['BDMAP_ID']==id]
            #tumors=tumors.to_dict(orient='records')
            return tumors

    def __len__(self):
        if self.mode == 'train':
            if self.gigantic_length:
                return len(self.img_list) * 100000
            else:
                return len(self.img_list)
        else:
            return len(self.img_list)

    def __getitem__(self, idx):
        start = time.time()
        
        idx = idx % len(self.img_list)
        
        #print('Loading:', self.img_list[idx], self.lab_list[idx])
        self.current_sample = self.img_list[idx]
        if self.load_augmented:
            #return self.load_augmented_data(idx)
            try:
                return self.load_augmented_data(idx)#loads and returns data already augmented and pre-saved
            except:
                #change index to another one at random
                idx = np.random.randint(len(self.img_list))
                try:
                    return self.load_augmented_data(idx)
                except:
                    print('FAILED TO LOAD AUGMENTED DATA:', self.img_list[idx], self.lab_list[idx])
            #    #print('FAILED TO LOAD AUGMENTED DATA:', self.img_list[idx], self.lab_list[idx])
            #    pass

        try:
            np_img = np.load(self.img_list[idx], mmap_mode='r', allow_pickle=False)
            if '.npz' in self.img_list[idx]:
                np_img = np_img['arr_0']
        except:
            print('Error loading:', self.img_list[idx])
            try:
                np_img = np.load(self.img_list[idx])
                if '.npz' in self.img_list[idx]:
                    np_img = np_img['arr_0']
            except:
                raise ValueError('Error loading:', self.img_list[idx])
        try:
            np_lab = np.load(self.lab_list[idx], mmap_mode='r', allow_pickle=False)
            if '.npz' in self.lab_list[idx]:
                np_lab = np_lab['arr_0']
        except:
            print('Error loading:', self.lab_list[idx])
            try:
                np_lab = np.load(self.lab_list[idx])
                if '.npz' in self.lab_list[idx]:
                    np_lab = np_lab['arr_0']
            except:
                raise ValueError('Error loading:', self.lab_list[idx])

        if self.img_list[idx] in self.UFO_paths:
            classes = self.classes_UFO
        else:
            classes = self.classes

        if np_lab.shape[0] != len(classes):
            print('Shape before unpack:', np_lab.shape, flush=True, file=sys.stderr)
            # 4. Unpack the bits along the same axis.
            np_lab = np.unpackbits(np_lab, axis=0)
            assert np_lab.shape[0] < len(classes) +10
            np_lab = np_lab[:len(classes)]
            ##print('Label unpacked:', np_lab.shape, flush=True, file=sys.stderr)
            ##print('Time to unpack:', time.time() - start_unpack, flush=True, file=sys.stderr)


        if self.mode == 'train':
            d, h, w = self.args.training_size
            #np_img, np_lab = augmentation.np_crop_3d(np_img, np_lab, [d+20, h+40, w+40], mode='random')

            tensor_img = torch.from_numpy(np_img).unsqueeze(0).unsqueeze(0)
            tensor_lab = torch.from_numpy(np_lab).unsqueeze(0)
            ##print('Time to load data:', time.time() - start, flush=True, file=sys.stderr)
            aug_start = time.time()

            del np_img, np_lab
            tensor_img, tensor_lab = tensor_img.contiguous(), tensor_lab.contiguous()
            #pad with zeros if the image is smaller than the training patch size + a little margin
            tensor_img, tensor_lab = augmentation.pad_volume_pair(tensor_img, tensor_lab, d+20, h+40, w+40)
            
            tensor_img, tensor_lab, tumor_dict, selected_tumor = self.crop(tensor_img, tensor_lab, idx, d, h, w)
            
            

            # Augmentation d'INTENSITÉ désactivée sur les items-RAPPORT en mode ivh_presence :
            # τ⁺/τ⁻ sont calibrés sur images non-augmentées ; l'aug d'intensité décalerait p_IVH
            # (donc s_i) et casserait cette cohérence. Les masques RSNA gardent l'aug (robustesse).
            _skip_int_aug = ('ivh_presence' in (getattr(self.args, 'loss', '') or '')) and \
                            (self.img_list[idx] in self.UFO_paths)
            if (not self.save_augmented) and (not _skip_int_aug):
                #this augmentation is online.
                if np.random.random() < 0.3:
                    tensor_img = augmentation.brightness_multiply(tensor_img, multiply_range=[0.7, 1.3])
                if np.random.random() < 0.3:
                    tensor_img = augmentation.brightness_additive(tensor_img, std=0.1)
                if np.random.random() < 0.3:
                    tensor_img = augmentation.gamma(tensor_img, gamma_range=[0.7, 1.5])
                if np.random.random() < 0.3:
                    tensor_img = augmentation.contrast(tensor_img, contrast_range=[0.7, 1.3])
                if np.random.random() < 0.3:
                    tensor_img = augmentation.gaussian_blur(tensor_img, sigma_range=[0.5, 1.5])
                if np.random.random() < 0.3:
                    std = np.random.random() * 0.2
                    tensor_img = augmentation.gaussian_noise(tensor_img, std=std)
        
        else:
            tensor_img = torch.from_numpy(np_img).unsqueeze(0).unsqueeze(0)#.float()
            tensor_lab = torch.from_numpy(np_lab).unsqueeze(0)#.to(torch.uint8)
            #assert type is int8
            assert tensor_lab.dtype == torch.int8
            assert tensor_img.dtype == torch.float32
            del np_img, np_lab

        tensor_img = tensor_img.squeeze(0)
        tensor_lab = tensor_lab.squeeze(0)

        assert tensor_img.shape[1:] == tensor_lab.shape[1:]
        
        #if the item is from the UFO dataset, we convert the labels to the atlas format--negative classes are set to 0, unknown classes are SET TO NAN.
        if self.img_list[idx] in self.UFO_paths:
            #convert to atlas format
            tensor_lab, unk_channels, unk_channels_tensor = self.assign_labels(tensor_lab,idx)
            if self.mode == 'train':
                tumor_volumes_in_crop,tumor_diameters=self.estimate_tumor_volume(idx,tumor_segment_crop=selected_tumor)
                chosen_segment_mask=self.get_chosen_segment_mask(tensor_lab, selected_tumor)
            else:
                # validation/test : pas de crop-sur-tumeur -> pas de selected_tumor ; ces
                # quantites (report-loss) sont ignorees par le retour test -> defaults.
                tumor_volumes_in_crop=[0,0,0,0,0,0,0,0,0,0]
                tumor_diameters=torch.zeros((10,3)).float()
                chosen_segment_mask = torch.zeros(tensor_lab.shape).type_as(tensor_lab)
        else:
            unk_channels_tensor = torch.zeros(tensor_lab.shape).type_as(tensor_lab)
            unk_channels = {}
            tumor_volumes_in_crop=[0,0,0,0,0,0,0,0,0,0]
            tumor_diameters=torch.zeros((10,3)).float()
            chosen_segment_mask = torch.zeros(tensor_lab.shape).type_as(tensor_lab)#it is important to define this as 0--or it will cause loss problems!

        dta={'tumor_in_crop':(selected_tumor if self.mode=='train' else None),
             'unknown_per_voxel':unk_channels}
        

        if self.save_augmented:
            self.save(tensor_img, tensor_lab, idx, tumor_dict, dta, unk_channels_tensor=unk_channels_tensor, tumor_volumes_in_crop=tumor_volumes_in_crop,chosen_segment_mask=chosen_segment_mask,tumor_diameters=tumor_diameters)
        ##print('Time to augment data:', time.time() - aug_start, flush=True, file=sys.stderr)


        if self.mode == 'train':
            ##print('Shapes:', tensor_img.shape, tensor_lab.shape)
            self.SanityAssertOutput(tensor_lab, unk_channels_tensor,torch.tensor(tumor_volumes_in_crop).float(),chosen_segment_mask.float(),selected_tumor=selected_tumor)
            if self.generate_pair is not None:
                tensor_img, tensor_lab = self.generate_pair(tensor_img.cpu().numpy())
                tensor_img, tensor_lab = torch.from_numpy(tensor_img).float(), torch.from_numpy(tensor_lab).float()
            
            # flag rapport IVH de cet item (par scan) : -1 si item-masque/atlas -> loss de présence l'ignore.
            _cid = os.path.basename(self.img_list[idx])
            for _suf in ('_gt.npz', '_gt.npy', '.npz', '.npy'):
                if _cid.endswith(_suf):
                    _cid = _cid[:-len(_suf)]; break
            y_ivh = self.ivh_flags.get(_cid, -1) if self.img_list[idx] in self.UFO_paths else -1
            # volume IVH oracle (mL) : cible du size-loss. -1 = non supervisé (pas un cas-rapport
            # _0 à masque valide -> masques RSNA, _1 corrompus, cas absents de la table).
            ivh_vol = self.ivh_oracle.get(_cid, -1.0) if self.img_list[idx] in self.UFO_paths else -1.0
            # bornes report-only (a,b) mL ; (-1,-1) = non supervisé (pas un cas-rapport dans la table)
            _ab = self.ivh_bounds.get(_cid, (-1.0, -1.0)) if self.img_list[idx] in self.UFO_paths else (-1.0, -1.0)

            retur = {"image":           tensor_img.clone(),
                    "label":           tensor_lab.clone(),
                    "unk_channels":    unk_channels_tensor.clone(),
                    "volumes":         torch.tensor(tumor_volumes_in_crop).float().clone(),
                    "mask":            chosen_segment_mask.float().clone(),
                    "diameters":       tumor_diameters.type_as(tensor_img).clone(),
                    "y_ivh":           torch.tensor([float(y_ivh)]),
                    "ivh_vol":         torch.tensor([float(ivh_vol)]),
                    "ivh_a":           torch.tensor([float(_ab[0])]),
                    "ivh_b":           torch.tensor([float(_ab[1])]),
                    }
            return retur
            
            #return tensor_img, tensor_lab, unk_channels_tensor,torch.tensor(tumor_volumes_in_crop).float(),chosen_segment_mask.float(),tumor_diameters.type_as(tensor_img)
        else:
            if self.generate_pair is not None:
                tensor_img, tensor_lab = self.generate_pair(tensor_img.cpu().numpy())
                tensor_img, tensor_lab = torch.from_numpy(tensor_img).float(), torch.from_numpy(tensor_lab).float()
            return tensor_img, tensor_lab, np.array(self.spacing_list[idx])
        
    def random_crop(self, tensor_img, tensor_lab, d, h, w):
        
        tensor_img, tensor_lab = augmentation.crop_3d(tensor_img, tensor_lab, [d+20, h+40, w+40], mode='random')
        if self.args.aug_device == 'gpu':
            tensor_img = tensor_img.cuda(self.args.proc_idx).float()
            tensor_lab = tensor_lab.cuda(self.args.proc_idx).long()
        if np.random.random() < 0.4:
            tensor_img, tensor_lab = augmentation.random_scale_rotate_translate_3d(tensor_img, tensor_lab, self.args.scale, self.args.rotate, self.args.translate)
            tensor_img, tensor_lab = augmentation.crop_3d(tensor_img, tensor_lab, self.args.training_size, mode='center')
        else:
            tensor_img, tensor_lab = augmentation.crop_3d(tensor_img, tensor_lab, [d, h, w], mode='random')
        return tensor_img, tensor_lab
    
    def random_crop_on_tumor(self, tensor_img, tensor_lab, d, h, w, fallback_crop=False,
                             ufo=False, tumor_case=None):
        
        
        
        #now we need the indexes
        if ufo:
            cls = self.classes_UFO
            lesion_classes = []
        else:
            cls = self.classes
            lesion_classes = self.lesion_classes

        # foreground = canaux sur lesquels centrer le crop.
        # ICH : 'brain' n'est pas un canal -> on prend TOUTES les structures cerebrales
        # (tous les canaux SAUF la lesion) pour garder le crop dans l'anatomie du cerveau.
        forg = []
        for c in self.tumor_class_names:
            if c == 'brain':
                forg += [i for i, cc in enumerate(cls) if 'lesion' not in cc.lower()]
            elif 'pancrea' in c and 'pancreas' in cls:
                forg.append(cls.index('pancreas'))
            elif 'kidney' in c:
                forg += [cls.index(k) for k in ('kidney_right', 'kidney_left') if k in cls]
            elif 'gall' in c and 'gall_bladder' in cls:
                forg.append(cls.index('gall_bladder'))
            elif c in cls:
                forg.append(cls.index(c))
        forg = sorted(set(forg))
        
        if tumor_case is None:
            tumor_case = tensor_lab[:,lesion_classes].sum()>0
            
        if np.random.random() < 0.4:
            #crop large, then rotate and crop small
            assert len(tensor_lab.shape) == 5
            tensor_img, tensor_lab = augmentation.random_crop_on_tumor(tensor_img, tensor_lab, lesion_classes, d+20, h+40, w+40,tumor_case,
                                 foreground_classes=forg)
            if self.args.aug_device == 'gpu':
                tensor_img = tensor_img.cuda(self.args.proc_idx).float()
                tensor_lab = tensor_lab.cuda(self.args.proc_idx).long()
            tensor_img, tensor_lab = augmentation.random_scale_rotate_translate_3d(tensor_img, tensor_lab, self.args.scale, self.args.rotate, self.args.translate)
            tensor_img, tensor_lab = augmentation.crop_3d(tensor_img, tensor_lab, self.args.training_size, mode='center')
            ##print('Shape of tensor after rotate tumor crop:', tensor_img.shape, tensor_lab.shape, flush=True, file=sys.stderr)

        else:
            #just crop on tumor
            assert len(tensor_lab.shape) == 5
            tensor_img, tensor_lab = augmentation.random_crop_on_tumor(tensor_img, tensor_lab, lesion_classes, d, h, w,tumor_case,
                                                                       foreground_classes=forg)
            if self.args.aug_device == 'gpu':
                tensor_img = tensor_img.cuda(self.args.proc_idx).float()
                tensor_lab = tensor_lab.cuda(self.args.proc_idx).long()
            ##print('Shape of tensor after tumor crop:', tensor_img.shape, tensor_lab.shape, flush=True, file=sys.stderr)
        ##print('Crop on tumor successful for:', self.img_list[idx], flush=True, file=sys.stderr)
        return tensor_img, tensor_lab
    
    def clean_subseg_list(self, tumor_segments):
        #split tumor segments that have /
        tmp=[]
        for segment in tumor_segments:
            if pd.isna(segment) or segment == 'u':
                continue
            else:
                sublist=segment.split(' / ')
                if sublist not in tmp:
                    tmp.append(sublist)
        tumor_segments = tmp
        tumor_segments_flat = list(set([item for sublist in tmp for item in sublist]))
        return tumor_segments, tumor_segments_flat
    
    def get_tumor_segment_labels(self, idx):
        """
        This function reads the LLM output for a given report, and its most importat outputs are subseg_with_only_known_sizes and organs_with_only_known_sizes_n_segments.
        These outputs represent organ/organ subsegments that contain tumors but do not contain tumors with unknown size.  
        """
        tumors=self.read_report(idx)
        if tumors is None:
            #no tumor, just do random crop
            retur = {'tumor_segments':[],
                    'tumor_segments_flat':[],
                    'tumor_organs':[],
                    'organs_with_unk_tumor_segment':[],
                    'organs_with_unk_tumor_size':[],
                    'organs_with_only_known_sizes_n_segments':[],
                    'subseg_with_only_known_sizes':[],
                    'subseg_with_unk_tumor_size':[],
                    'subsegs_in_organs_with_unk':[]}
            #print('No tumor found for:', self.img_list[idx], flush=True, file=sys.stderr)
            return retur,tumors
        else:
            #tumor is present
            tumor_segments = tumors['Standardized Location'].tolist()
            if self.args.no_pancreas_subseg:
                #print(f'Segments before removing pancreas subseg: {tumor_segments}', flush=True, file=sys.stderr)
                #print(f'tumor organs: {tumors["Standardized Organ"].tolist()}', flush=True, file=sys.stderr)
                tumor_segments = []
                for s in tumors['Standardized Location'].tolist():
                    if isinstance(s,str) and (('pancrea' in s) or ('head' in s) or ('tail' in s) or ('body' in s)):
                        tumor_segments.append('pancreas')
                    else:
                        tumor_segments.append(s)
                print('Pancreas subseg removed', flush=True, file=sys.stderr)
                if not self.args.pancreas_only:
                    raise ValueError('no_pancreas_subseg only implemented for pancreas_only. If we remove kidney segment we will have a problem, as right and left are seen as segments')
            # ICH : pas de colonne 'Tumor Size (mm)'. Taille inconnue <=> Unknow Tumor Size != 'no'.
            tumor_unknown = tumors['Unknow Tumor Size'].astype(str).str.strip().str.lower().ne('no').tolist()
            tumor_organs = tumors['Standardized Organ'].tolist()
            
            #print('UFO: No lesion Case?', tumors['no lesion'].values[0], flush=True, file=sys.stderr)


            #check which organs have tumors with unknown size or segment
            organs_with_unk_tumor_segment = []
            organs_with_unk_tumor_size = []
            #and which subsegments have unknown size
            subseg_with_unk_tumor_size = []
            for i in list(range(len(tumor_organs))):
                if tumor_unknown[i]:
                    organs_with_unk_tumor_size.append(tumor_organs[i])
                    subseg_with_unk_tumor_size.append(tumor_segments[i])
                if pd.isna(tumor_segments[i]) or tumor_segments[i] == 'u':
                    organs_with_unk_tumor_segment.append(tumor_organs[i])

            #check which segments are in an organ with some unknown tumor size or segment
            subsegs_in_organs_with_unk = []
            for i in list(range(len(tumor_organs))):
                #check if the organ is not in the list of organs with unknown tumor segment
                if tumor_organs[i] in organs_with_unk_tumor_segment or tumor_organs[i] in organs_with_unk_tumor_size:
                    subsegs_in_organs_with_unk.append(tumor_segments[i])

            

            tumor_segments, tumor_segments_flat = self.clean_subseg_list(tumor_segments)
            subseg_with_unk_tumor_size, subseg_with_unk_tumor_size_flat = self.clean_subseg_list(subseg_with_unk_tumor_size)
            subsegs_in_organs_with_unk, subsegs_in_organs_with_unk_flat = self.clean_subseg_list(subsegs_in_organs_with_unk)

            tumor_organs = list(set(organ for organ in tumor_organs if not pd.isna(organ) and organ != 'u'))
            organs_with_unk_tumor_segment = list(set(organ for organ in organs_with_unk_tumor_segment if not pd.isna(organ) and organ != 'u'))
            organs_with_unk_tumor_size = list(set(organ for organ in organs_with_unk_tumor_size if not pd.isna(organ) and organ != 'u'))

            #subsegments with only known sizes
            subseg_with_only_known_sizes = list(set(tumor_segments_flat) - set(subseg_with_unk_tumor_size_flat) - set(subsegs_in_organs_with_unk_flat))
            #organs with only known sizes and locations of tumors
            organs_with_only_known_sizes_n_segments = list(set(tumor_organs) - set(organs_with_unk_tumor_segment) - set(organs_with_unk_tumor_size))

            #for subseg_with_only_known_sizes, you must check tumor_segments, and consider segments that come in pairs
            #check if some sub-segment is in more than one item in the list, if so, merge the items
            tmp=[]
            for segment in subseg_with_only_known_sizes:
                #get all items that contain the segment in the list tumor_segments
                items = [item for item in tumor_segments if segment in item]
                #flatten
                items = list(set([item for sublist in items for item in sublist]))
                #items represent a list of sub-segments that share tumors with segment
                #check if any of them is in the list of prohibted segments
                if any(item in subseg_with_unk_tumor_size_flat for item in items) or \
                   any(item in subsegs_in_organs_with_unk_flat for item in items):
                    continue
                else:
                    tmp.append(items)
            subseg_with_only_known_sizes=tmp
            

            #create a big dict with the variables here
            retur = {'tumor_segments':tumor_segments,
                    'tumor_segments_flat':tumor_segments_flat,
                    'tumor_organs':tumor_organs,
                    'organs_with_unk_tumor_segment':organs_with_unk_tumor_segment,
                    'organs_with_unk_tumor_size':organs_with_unk_tumor_size,
                    'organs_with_only_known_sizes_n_segments':organs_with_only_known_sizes_n_segments,
                    'subseg_with_only_known_sizes':subseg_with_only_known_sizes,
                    'subseg_with_unk_tumor_size':subseg_with_unk_tumor_size,
                    'subsegs_in_organs_with_unk':subsegs_in_organs_with_unk}
            #raise ValueError('You must change the handling of this function output everywhere it is used')
            #print('Tumor Dict:', tumors[['Standardized Location','Tumor Size (mm)','Standardized Organ']])
            #print('subseg_with_only_known_sizes:', retur['subseg_with_only_known_sizes'], flush=True, file=sys.stderr)
            #print('organs_with_only_known_sizes_n_segments:', retur['organs_with_only_known_sizes_n_segments'], flush=True, file=sys.stderr)
            #print('XXXXXXXX Tumor Found for:', self.img_list[idx], flush=True, file=sys.stderr)
            return retur,tumors

    def get_random_tumor_seg_mask(self, tensor_lab, tumor_segment, exclude=None,classes=None):
        #print('Selected tumor segment:', tumor_segment, flush=True, file=sys.stderr)
        #get the mask for a given segment/organ or segment list
        
        if not isinstance(tumor_segment, list):
            tumor_segment = [tumor_segment]

        # ICH : la localisation du rapport (Standardized Location) EST deja le nom du
        # masque structure (frontal_lobe, thalamus, ventricle, ...). Aucun remapping,
        # contrairement au pancreas/foie/rein de R-Super.
        segment_labels = list(tumor_segment)

        #print('Segment labels are:', segment_labels, flush=True, file=sys.stderr)
        for label in segment_labels:
            if label not in self.classes_UFO:
                raise ValueError('Label %s not in classes_UFO'%label)

        if len(tensor_lab.shape) == 4:
            tensor_lab = tensor_lab.unsqueeze(0)
        assert len(tensor_lab.shape) == 5, f'Label tensor must have 5 dimensions, but got {len(tensor_lab.shape)} dimensions and shape {tensor_lab.shape}'
        
        if classes is None:
            raise ValueError('Classes is mandatory')

        
        tumor_segment_labels = []
        for i,clss in enumerate(classes,0):
            if clss in segment_labels:
                tumor_segment_labels.append(i)

        #print('Label indices of tumor segment are:', tumor_segment_labels, flush=True, file=sys.stderr)
        
        #get the tumor segment mask
        tumor_segment_mask=[]
        #print('The shape of tensor_lab is:', tensor_lab.shape, flush=True, file=sys.stderr)
        for i in range(tensor_lab.shape[1]):
            if i in tumor_segment_labels:
                tumor_segment_mask.append(tensor_lab[:,i])
        tumor_segment_mask=torch.stack(tumor_segment_mask,axis=0)
        tumor_segment_mask=tumor_segment_mask.sum(0)
        #binarize
        tumor_segment_mask[tumor_segment_mask>0]=1
        #assert tumor_segment_mask.sum().item()!=0.0, f'problem in case {self.current_sample}, tumor segment mask is empty, crop is in {tumor_segment}'
        return tumor_segment_mask

    def get_chosen_segment_mask(self, tensor_lab, tumor_segment):
        if tumor_segment in ('random', 'ventricle_ivh'):
            # 'ventricle_ivh' : mode loss-de-présence -> pas de size-loss, chosen_segment vide
            # (la présence utilise le flag y_ivh + le canal ventricule, pas ce masque).
            return torch.zeros_like(tensor_lab).type_as(tensor_lab)
        # 'ich_pseudo' (cas ancre) : la region EST le pseudo-masque (canal ich_lesion), pas une structure.
        if tumor_segment == 'ich_pseudo':
            tumor_segment = 'ich_lesion'
        print('Chosen segment:', tumor_segment, flush=True, file=sys.stderr)
        segment_mask = self.get_random_tumor_seg_mask(tensor_lab, tumor_segment,classes=self.classes).squeeze(0)
        if segment_mask.sum().item()==0.0:
            # tumeur sortie du crop (rare, ex rotation) -> item traite en fond (exclu de la size-loss).
            return torch.zeros_like(tensor_lab).type_as(tensor_lab)
        #apply it to the lesion classes
        segment_mask_lesion_ch = []
        # ICH : la region (union des structures citees par le rapport) va dans le canal
        # 'ich_lesion' ; tous les autres canaux (structures) = 0.
        for c in self.classes:
            if 'ich_lesion' in c:
                segment_mask_lesion_ch.append(segment_mask)
            else:
                segment_mask_lesion_ch.append(torch.zeros_like(tensor_lab[0]).type_as(tensor_lab))
        segment_mask_lesion_ch = torch.stack(segment_mask_lesion_ch,axis=0)
        assert segment_mask_lesion_ch.sum().item()!=0.0, f'problem in case {self.current_sample}, chosen segment mask is empty, crop is in {tumor_segment}'
        return segment_mask_lesion_ch
            
    
    def crop(self, tensor_img, tensor_lab, idx, d, h, w):
        if self.tumor_annotated_seg[self.img_list[idx]]:
            #print('This is an image with per-voxel annotations:'+self.img_list[idx], flush=True, file=sys.stderr)
            #for data with per-voxel tumor annotations
            #10% random crop probability is already inside the augmentation.random_crop_on_tumor
            error=False
            try:
                tensor_img, tensor_lab = self.random_crop_on_tumor(tensor_img, tensor_lab, d, h, w, ufo=False)
            except:
                error=True
                #print('Error cropping on tumor for:', self.img_list[idx], flush=True, file=sys.stderr)

            if not self.crop_on_tumor or error:
                tensor_img, tensor_lab = self.random_crop(tensor_img, tensor_lab, d, h, w)
                ##print('Shape of tensor after random crop:', tensor_img.shape, tensor_lab.shape, flush=True, file=sys.stderr)
            return tensor_img, tensor_lab, None, None
        else:
            #print('This is an image with tumor annotations from reports:'+self.img_list[idx], flush=True, file=sys.stderr)
            #data without per-voxel tumor annotations, just reports mentioning tumors
            segments,tumor_dict=self.get_tumor_segment_labels(idx)

            # === IVH-PRÉSENCE / SIZE : crop centré sur le VENTRICULE (la région d'ancre R_pool =
            # ventricule dilaté doit être dans le crop ; crop_foreground_3d garantit le ventricule
            # entier, sinon fallback). Sentinel 'ventricle_ivh' -> chosen_segment_mask/volume vides
            # (le size_report_loss standard skip) ; les hooks ivh_presence/ivh_size utilisent le
            # canal ventricule + (y_ivh | ivh_vol).
            if ('ivh_presence' in (getattr(self.args, 'loss', '') or '')) or \
               ('ivhvol' in (getattr(self.args, 'loss', '') or '')) or \
               ('ivhbounds' in (getattr(self.args, 'loss', '') or '')):
                _v = [i for i, c in enumerate(self.classes_UFO) if c.lower() == 'ventricle']
                if _v and float(tensor_lab[:, _v].sum()) > 0:
                    vfg = (tensor_lab[:, _v].sum(1) > 0).float()
                    out = augmentation.crop_foreground_3d(tensor_ct=tensor_img, tensor_lab=tensor_lab,
                                                          foreground=vfg, crop_size=[d, h, w])
                    if isinstance(out, tuple):
                        return out[0], out[1], tumor_dict, 'ventricle_ivh'

            # === CAS ANCRE : pseudo-masque ICH present -> pipeline 100% PSEUDO-MASQUE.
            # Centrage + volume (Vr) + chosen_segment_mask + unk sont bases sur le pseudo-masque,
            # PLUS sur la 'Standardized Location' (obsolete : containment ICH ~9%). La structure ne
            # sert plus que de fallback pour les cas SANS pseudo (gate/no-blob) traites plus bas.
            _ich = [i for i, c in enumerate(self.classes_UFO) if 'ich_lesion' in c.lower()]
            if _ich and float(tensor_lab[:, _ich].sum()) > 0:
                if np.random.random() < 0.1:
                    # 10% crop aleatoire (negatifs / diversite) -> pas de structure non plus
                    tensor_img, tensor_lab = self.random_crop_on_tumor(tensor_img, tensor_lab, d, h, w, tumor_case=False, ufo=True)
                    return tensor_img, tensor_lab, tumor_dict, 'random'
                pseudo_fg = (tensor_lab[:, _ich].sum(1) > 0).float()          # (1,D,H,W)
                out = augmentation.crop_foreground_3d(tensor_ct=tensor_img, tensor_lab=tensor_lab,
                                                      foreground=pseudo_fg, crop_size=[d, h, w])
                if isinstance(out, tuple):
                    return out[0], out[1], tumor_dict, 'ich_pseudo'
                # pseudo trop grand pour le crop (rare) -> fallback structure ci-dessous

            if len(segments['subseg_with_only_known_sizes'])>0:
                segment_options=segments['subseg_with_only_known_sizes']
            elif len(segments['organs_with_only_known_sizes_n_segments'])>0:
                segment_options=segments['organs_with_only_known_sizes_n_segments']
            elif len(segments['subseg_with_only_known_sizes'])>0:
                segment_options=segments['subseg_with_only_known_sizes']
            else:
                #no tumor, do random cropping
                tensor_img, tensor_lab = self.random_crop_on_tumor(tensor_img, tensor_lab, d, h, w,tumor_case=False,ufo=True)
                return tensor_img, tensor_lab, tumor_dict, 'random'
            
            #crop around the tumor organ/subsegment 
            # 90% chance of cropping on tumor:
            if np.random.random() < 0.1:
                #random crop, low chance
                tensor_img, tensor_lab = self.random_crop(tensor_img, tensor_lab, d, h, w)
                print('Random crop by chance', flush=True, file=sys.stderr)
                return tensor_img, tensor_lab, tumor_dict, 'random'
            else:
                #randomly pick a segment
                tumor_segment = random.choice(segment_options)
                #print('Chosen segment a:', tumor_segment, flush=True, file=sys.stderr)
                #get the mask for the tumor segment
                tumor_segment_mask=self.get_random_tumor_seg_mask(tensor_lab, tumor_segment,classes=self.classes_UFO)
                
                if tumor_segment_mask.sum().item()==0.0:
                    self.zero_masks[self.current_sample]=tumor_segment
                    #save as yaml
                    with open(os.path.join(DEBUG_OUTPUT_ROOT, 'zero_masks.yaml'), 'w') as f:
                        yaml.dump(self.zero_masks, f)
                    #remove tumor_segment from segment_options
                    segment_options = [seg for seg in segment_options if seg not in [tumor_segment]]
                    if len(segment_options)==0:
                        tensor_img, tensor_lab = self.random_crop_on_tumor(tensor_img, tensor_lab, d, h, w, tumor_case=False,ufo=True)
                        print('Random crop because of empty mask', flush=True, file=sys.stderr)
                        return tensor_img, tensor_lab, tumor_dict, 'random'
                    else:
                        tumor_segment = random.choice(segment_options)
                        tumor_segment_mask=self.get_random_tumor_seg_mask(tensor_lab, tumor_segment,classes=self.classes_UFO)
                        if tumor_segment_mask.sum().item()==0.0:
                            #random crop
                            tensor_img, tensor_lab = self.random_crop_on_tumor(tensor_img, tensor_lab, d, h, w, tumor_case=False,ufo=True)
                            print('Random crop because of empty mask', flush=True, file=sys.stderr)
                            return tensor_img, tensor_lab, tumor_dict, 'random'

                # Fallback structure (cas SANS pseudo-masque : gate/no-blob). Les cas ancres sont
                # deja partis via le chemin 'ich_pseudo' plus haut.
                out = augmentation.crop_foreground_3d(tensor_ct=tensor_img, tensor_lab=tensor_lab, foreground=tumor_segment_mask,
                                                      crop_size=[d, h, w])
                if isinstance(out, tuple):
                    tensor_img, tensor_lab, cropped_forg = out
                    print('>>>>>>>>>>Crop on tumor successful for:', self.img_list[idx], flush=True, file=sys.stderr)
                    return tensor_img, tensor_lab, tumor_dict, tumor_segment
                else:
                    print('Error cropping around tumor for:'+self.img_list[idx]+'---'+out, flush=True, file=sys.stderr)
                    if len(segment_options)==1:
                        #random crop 
                        print('Error cropping around tumor for:'+self.img_list[idx]+'---'+out, flush=True, file=sys.stderr)
                        tensor_img, tensor_lab = self.random_crop_on_tumor(tensor_img, tensor_lab, d, h, w, tumor_case=False,ufo=True)
                        return tensor_img, tensor_lab, tumor_dict, 'random'
                    #select another tumor segment
                    #get a random segment that is not in tumor_segment
                    segment_options = [seg for seg in segment_options if seg not in [tumor_segment]]
                    if len(segment_options)==0:
                        print('Error cropping around tumor for:'+self.img_list[idx]+'---'+out, flush=True, file=sys.stderr)
                        tensor_img, tensor_lab = self.random_crop_on_tumor(tensor_img, tensor_lab, d, h, w, tumor_case=False,ufo=True)
                        return tensor_img, tensor_lab, tumor_dict, 'random'
                    tumor_segment = random.choice(segment_options)
                    #get the mask for the tumor segment
                    tumor_segment_mask=self.get_random_tumor_seg_mask(tensor_lab, tumor_segment,classes=self.classes_UFO)
                    out = augmentation.crop_foreground_3d(tensor_ct=tensor_img, tensor_lab=tensor_lab, foreground=tumor_segment_mask, crop_size=[d, h, w])
                    if isinstance(out, tuple):
                        tensor_img, tensor_lab, cropped_forg = out
                        print('>>>>>>>>>>Crop on tumor successful for:', self.img_list[idx], flush=True, file=sys.stderr)
                        return tensor_img, tensor_lab, tumor_dict, tumor_segment
                    else:
                        print('Error cropping around tumor for:'+self.img_list[idx]+'---'+out, flush=True, file=sys.stderr)
                        #random crop
                        tensor_img, tensor_lab = self.random_crop_on_tumor(tensor_img, tensor_lab, d, h, w, tumor_case=False,ufo=True)
                        return tensor_img, tensor_lab, tumor_dict, 'random'

    def save(self, tensor_img, tensor_lab, idx, tumor_dict=None, dta=None, unk_channels_tensor=None,
            tumor_volumes_in_crop=None, chosen_segment_mask=None,tumor_diameters=None):
        """
        Saves the augmented image/label pair to disk if a destination was specified.
        Uses numpy .npy format and keeps the original naming scheme.
        """
        os.makedirs(self.save_destination, exist_ok=True)

        # Keep the same filenames as the original
        base_img_name = os.path.basename(self.img_list[idx])   # e.g. "xxx.npy"
        base_lab_name = os.path.basename(self.lab_list[idx])   # e.g. "xxx_gt.npy"

        img_filename = os.path.join(self.save_destination, base_img_name)
        lab_filename = os.path.join(self.save_destination, base_lab_name)

        np_img = tensor_img.cpu().numpy()
        np_lab = tensor_lab.cpu().numpy().astype(np.bool_)  

        #print('Number of labels:',np_lab.shape[0], flush=True, file=sys.stderr)
        np_lab = np.packbits(np_lab, axis=0) #from bool to uint8 - reduce the channels dimension by 8. Each voxel is saved a a byte anyway. This reduce the size of the file by 8.
        ##print('Shape of label after packing:', np_lab.shape)
        
        img_filename = img_filename.replace('.npz','.npy')
        lab_filename = lab_filename.replace('.npz','.npy')

        # Save as .npy
        np.save(img_filename, np_img)
        np.save(lab_filename, np_lab)
        print('Saved:',img_filename, flush=True, file=sys.stderr)
        print('Saved:',lab_filename, flush=True, file=sys.stderr)


        if unk_channels_tensor is not None:
            unk_ch = unk_channels_tensor.cpu().numpy().astype(np.bool_)
            unk_channels_tensor = np.packbits(unk_ch, axis=0)
            np.save(lab_filename.replace('.npy','_unk.npy'), unk_channels_tensor)

        if chosen_segment_mask is not None:
            chosen_segment_mask = chosen_segment_mask.cpu().numpy().astype(np.bool_)
            chosen_segment_mask = np.packbits(chosen_segment_mask, axis=0)
            np.save(lab_filename.replace('.npy','_chosen_tumor_segment.npy'), chosen_segment_mask)

        if tumor_dict is not None:
            tumor_dict.to_csv(os.path.join(self.save_destination, img_filename.replace('.npy','.csv')), index=False)
        if dta is not None:
            with open(os.path.join(self.save_destination, img_filename.replace('.npy','.json')), "w") as f:
                json.dump(dta, f)
        if tumor_volumes_in_crop is not None:
            with open(os.path.join(self.save_destination, img_filename.replace('.npy','_tumor_volumes.json')), "w") as f:
                json.dump(tumor_volumes_in_crop, f)
        
        if tumor_diameters is not None:
            tumor_diameters = tumor_diameters.cpu().numpy().tolist()
            with open(os.path.join(self.save_destination, img_filename.replace('.npy','_tumor_diameters.json')), "w") as f:
                json.dump(tumor_diameters, f)

        self.save_counter += 1

    def load_augmented_data(self, idx):
        # We'll assume the user has already run the dataset once to save the augmented data.
        if self.save_destination is None:
            raise ValueError("load_augmented=True but save_destination=None. Cannot load augmented data.")
        
        #print('Loading augmented data for:', self.img_list[idx], flush=True, file=sys.stderr)

        start = time.time()

        # Derive the filenames from the original naming scheme
        base_img_name = os.path.basename(self.img_list[idx])    # e.g. "xxx.npy"
        base_lab_name = os.path.basename(self.lab_list[idx])    # e.g. "xxx_gt.npy"
        
        # Replace npz by npy
        base_img_name = base_img_name.replace('.npz', '.npy')
        base_lab_name = base_lab_name.replace('.npz', '.npy')

        aug_img_path = os.path.join(self.save_destination, base_img_name)
        aug_lab_path = os.path.join(self.save_destination, base_lab_name)
        
        # Load the augmented data
        np_img = np.load(aug_img_path, allow_pickle=False)  # shape as saved
        tensor_img = torch.from_numpy(np_img).unsqueeze(0).unsqueeze(0).float()
        ##print('Time to load augmented image:', time.time() - start, flush=True, file=sys.stderr)
        start = time.time()
        ##print shapes
        ##print('Shape:', np_img.shape, np_lab.shape)

        # Convert to torch
        # The code expects image to be float32 and label int8 (for checking).
        np_lab = np.load(aug_lab_path, allow_pickle=False)  # uint8

        # 4. Unpack the bits along the same axis.
        if np_lab.shape[0] != len(self.classes):
            #print('Shape before unpack:', np_lab.shape, flush=True, file=sys.stderr)
            start_unpack = time.time()
            # 4. Unpack the bits along the same axis.
            np_lab = np.unpackbits(np_lab, axis=0)
            assert np_lab.shape[0] < self.num_classes +10
            assert np_lab.shape[0] >= self.num_classes
            np_lab = np_lab[:self.num_classes]
            #print('Label unpacked:', np_lab.shape, flush=True, file=sys.stderr)
            ##print('Time to unpack:', time.time() - start_unpack, flush=True, file=sys.stderr)

        tensor_lab = torch.from_numpy(np_lab).unsqueeze(0)

        ##print('Time to load augmented label:', time.time() - start, flush=True, file=sys.stderr)
        aug_start = time.time()

        tensor_img = tensor_img.squeeze(0)
        tensor_lab = tensor_lab.squeeze(0)

        
        if self.mode == 'train':
            #this augmentation is online.
            if np.random.random() < 0.3:
                tensor_img = augmentation.brightness_multiply(tensor_img, multiply_range=[0.7, 1.3])
            if np.random.random() < 0.3:
                tensor_img = augmentation.brightness_additive(tensor_img, std=0.1)
            if np.random.random() < 0.3:
                tensor_img = augmentation.gamma(tensor_img, gamma_range=[0.7, 1.5])
            if np.random.random() < 0.3:
                tensor_img = augmentation.contrast(tensor_img, contrast_range=[0.7, 1.3])
            if np.random.random() < 0.3:
                tensor_img = augmentation.gaussian_blur(tensor_img, sigma_range=[0.5, 1.5])
            if np.random.random() < 0.3:
                std = np.random.random() * 0.2 
                tensor_img = augmentation.gaussian_noise(tensor_img, std=std)
            ##print('Applied augmentation online!')
        
        ##print('Augmentation deactivated!')

        # You can still call save_sanity_check if desired
        #self.save_sanity_check(tensor_img, tensor_lab, idx)

        ##print('Time augmenting data:', time.time() - aug_start, flush=True, file=sys.stderr)

        tensor_img = tensor_img.squeeze(0)

        ##print('Shapes:', tensor_img.shape, tensor_lab.shape, flush=True, file=sys.stderr)

        if self.mode == 'train':
            if self.img_list[idx] not in self.UFO_paths:
                #annotated per-voxel, no unknnown voxel
                unk_channels_list=torch.zeros(tensor_lab.shape).type_as(tensor_lab)
                tumor_volumes_in_crop=[0,0,0,0,0,0,0,0,0,0]
                tumor_diameters=torch.zeros((10,3)).float()
                chosen_segment_mask=torch.zeros_like(tensor_lab).type_as(tensor_lab)
            else:
                #try loading unk_channels_list if saved
                unk_pth=aug_lab_path.replace('_gt.npy','_gt_unk.npy')
                if os.path.exists(unk_pth):
                    unk_channels_tensor = np.load(unk_pth, allow_pickle=False)
                    if unk_channels_tensor.shape[0] != len(self.classes):
                        unk_channels_tensor = np.unpackbits(unk_channels_tensor, axis=0)
                        unk_channels_tensor = unk_channels_tensor[:len(self.classes)]
                    unk_channels_list = torch.from_numpy(unk_channels_tensor)
                    #print(f'----------------UNK WAS LOADED FROM {unk_pth}', flush=True, file=sys.stderr)
                else:
                    unk_channels_list=self.define_unknown_voxels(tensor_lab,idx)
                    #print('----------------UNK WAS CREATED', flush=True, file=sys.stderr)
                #load the json file
                with open(os.path.join(self.save_destination, base_img_name.replace('.npy','.json')), "r") as f:
                    dta=json.load(f)
                tumor_volumes_in_crop,tumor_diameters=self.estimate_tumor_volume(idx,tumor_segment_crop=dta['tumor_in_crop'])
                if os.path.exists(aug_lab_path.replace('.npy','_chosen_tumor_segment.npy')):
                    chosen_segment_mask = np.load(aug_lab_path.replace('.npy','_chosen_tumor_segment.npy'), allow_pickle=False)
                    if chosen_segment_mask.shape[0] != len(self.classes):
                        chosen_segment_mask = np.unpackbits(chosen_segment_mask, axis=0)
                        chosen_segment_mask = chosen_segment_mask[:self.num_classes]
                    chosen_segment_mask = torch.from_numpy(chosen_segment_mask)
                else:
                    chosen_segment_mask=self.get_chosen_segment_mask(tensor_lab, dta['tumor_in_crop'])
            #print('LOADED AUGMENTED DATA', tensor_lab.shape, 'From:', os.path.join(self.save_destination, base_lab_name), flush=True, file=sys.stderr)
            self.SanityAssertOutput(tensor_lab, unk_channels_list, torch.tensor(tumor_volumes_in_crop).float(), chosen_segment_mask.float(),selected_tumor='')
            if self.generate_pair is not None:
                tensor_img, tensor_lab = self.generate_pair(tensor_img.cpu().numpy())
                tensor_img, tensor_lab = torch.from_numpy(tensor_img).float(), torch.from_numpy(tensor_lab).float()
            retur = {"image":           tensor_img,
                    "label":           tensor_lab,
                    "unk_channels":    unk_channels_list,
                    "volumes":         torch.tensor(tumor_volumes_in_crop).float(),
                    "mask":            chosen_segment_mask.float(),
                    "diameters":       tumor_diameters.type_as(tensor_img),}
            return retur
            
            #return tensor_img, tensor_lab, unk_channels_list, torch.tensor(tumor_volumes_in_crop).float(), chosen_segment_mask.float(), tumor_diameters.type_as(tensor_img)
        else:
            #print('LOADED AUGMENTED DATA', tensor_lab.shape, 'From:', os.path.join(self.save_destination, base_lab_name), flush=True, file=sys.stderr)
            if self.generate_pair is not None:
                tensor_img, tensor_lab = self.generate_pair(tensor_img.cpu().numpy())
                tensor_img, tensor_lab = torch.from_numpy(tensor_img).float(), torch.from_numpy(tensor_lab).float()
            return tensor_img, tensor_lab, np.array(self.spacing_list[idx])

    def save_sanity_check(self, img, lab, idx):
        """Save the image and labels to NIfTI format for sanity checking."""
        if self.saved_count < 10:
            save_dir = os.path.join(DEBUG_OUTPUT_ROOT, 'SanityCheck')
            os.makedirs(save_dir, exist_ok=True)

            img_folder = os.path.join(save_dir, f'img{self.saved_count + 1}')
            os.makedirs(img_folder, exist_ok=True)

            # Save the image
            img_nifti = sitk.GetImageFromArray(img.squeeze().cpu().numpy())
            ##print shape
            ##print('Shape:', img.squeeze().cpu().numpy().shape)
            img_nifti.SetSpacing(self.spacing_list[idx])
            sitk.WriteImage(img_nifti, os.path.join(img_folder, 'CT.nii.gz'))

            # Save the labels
            for i, cls in enumerate(self.classes):
                label_array = (lab[i].squeeze().cpu().numpy()).astype(np.int8)
                if label_array.max() > 0:  # Save only if the label exists
                    label_nifti = sitk.GetImageFromArray(label_array)
                    label_nifti.SetSpacing(self.spacing_list[idx])
                    sitk.WriteImage(label_nifti, os.path.join(img_folder, f'{cls}.nii.gz'))

            self.saved_count += 1
    
    def assign_labels(self, tensor_lab, idx):
        """
        UFO data is not annotated per-voxel for some classes, making classes and classes_UFO missmatch. This function adds zero channels for missing classes, and creates a unk_channels dict explining which class is UNKNOWN.
        Some classes are missing but we know they are truly zero, so we do not add them to unk_channels.
        If the missing class is not a lesion (e.g., an organ we do not have pseudo-annotations for) we assign it to unk_channels.
        If it is a lesion, we check tumor_dict. tumor_dict, extracted from the report, explains which organ/segments present tumors. We check if these organs/segments are present in tensor_lab (cropped).
        Tumor labels with a corresponding tumor segment in the crop -> assign to unk_channels (we do not know where the tumor is).
        Tumor labels withour corresponding tumor segment in the crop -> assign label 0 (negative for tumor in the crop).
        """
        # ICH : le dataset-RAPPORTS fournit les 12 structures per-voxel ; la lesion n'est
        # PAS annotee. On reconstruit le label au format self.classes (structures + ich_lesion)
        # et on marque comme INCONNUS (unk=1) les voxels ou la BCE ne doit pas s'appliquer.
        clss_UFO_to_idx = {clss: i for i, clss in enumerate(self.classes_UFO)}
        all_data, tumor_dict = self.get_tumor_segment_labels(idx)

        # regions (structures) portant une lesion dans TOUT le CT -> liste aplatie de noms.
        # tumor_segments est une liste de listes (clean_subseg_list : split sur ' / ').
        tumor_regions = set()
        for item in all_data['tumor_segments']:
            if isinstance(item, list):
                tumor_regions.update(x for x in item if isinstance(x, str))
            elif isinstance(item, str):
                tumor_regions.add(item)
        tumor_regions = [r for r in tumor_regions if r in clss_UFO_to_idx]

        # masque des voxels "structure-lesion presente DANS LE CROP" (localisation per-voxel
        # inconnue -> la volume/ball loss s'en charge, la BCE doit les ignorer).
        # On inclut le canal PSEUDO-MASQUE ICH (ich_lesion) : le crop est CENTRE dessus donc il
        # est present. Sans ca, si la structure rapportee sort du crop pseudo-centre,
        # unk_lesion_region est vide -> unk_voxels==0 alors que chosen_segment_mask>0 (repli
        # pseudo dans get_chosen_segment_mask) -> crash assertion (losses_foundation l.894).
        region_idx = set(clss_UFO_to_idx[r] for r in tumor_regions)
        region_idx.update(i for i, c in enumerate(self.classes_UFO) if 'ich_lesion' in c.lower())
        unk_lesion_region = torch.zeros(tensor_lab[0].shape).type_as(tensor_lab[0])
        lesion_in_crop = False
        for r_idx in region_idx:
            if tensor_lab[r_idx].max() > 0:
                unk_lesion_region[tensor_lab[r_idx] > 0] = 1
                lesion_in_crop = True

        unk_channels = {}
        unk_channels_list = []
        label = []
        assert len(tensor_lab.shape) == 4
        for j, clss in enumerate(self.classes, 0):
            if clss in clss_UFO_to_idx:
                # structure connue per-voxel -> label = masque, rien d'inconnu
                label.append(tensor_lab[clss_UFO_to_idx[clss]])
                unk_channels_list.append(torch.zeros(tensor_lab[0].shape).type_as(tensor_lab[0]))
            elif 'lesion' in clss.lower():
                # ich_lesion : aucune annotation per-voxel. Inconnu sur les structures
                # rapportees presentes dans le crop ; background connu ailleurs.
                label.append(torch.zeros(tensor_lab[0].shape).type_as(tensor_lab[0]))
                unk_channels[clss] = j
                if lesion_in_crop:
                    unk_channels_list.append(unk_lesion_region)
                else:
                    unk_channels_list.append(torch.zeros(tensor_lab[0].shape).type_as(tensor_lab[0]))
            else:
                # classe non-lesion absente du dataset UFO -> entierement inconnue
                label.append(torch.zeros(tensor_lab[0].shape).type_as(tensor_lab[0]))
                unk_channels[clss] = j
                unk_channels_list.append(torch.ones(tensor_lab[0].shape).type_as(tensor_lab[0]))

        label = torch.stack(label, dim=0)
        unk_channels_list = torch.stack(unk_channels_list, 0)
        assert len(label.shape) == 4
        if lesion_in_crop:
            assert unk_channels_list.sum() > 0, f'unk_channels_list vide malgre une lesion dans le crop, cas {self.current_sample}'
        return label, unk_channels, unk_channels_list.type_as(label)
    
    def define_unknown_voxels(self, label, idx):
        """
        Defines the unknown voxels in the image. Unlike assign_labels, this function assumes your labels (tensor_lab) are already in the final format, with the correct number of channels, in the order of self.classes.
        unk_channels is a dictionary with the classes that are unknown.
        """

        #we must first re-create the tensor_lab (input of the assign_labels function), from label, the output of the assign_labels function.
        clss_to_idx = {clss: i for i, clss in enumerate(self.classes)}
        clss_UFO_to_idx = {clss: i for i, clss in enumerate(self.classes_UFO)}
        tensor_lab = []
        bkg = None  # ICH : pas de canal 'background' dans classes_UFO (12 structures)
        for j,clss in enumerate(self.classes_UFO,0):
            ##print('j:',j,flush=True, file=sys.stderr)
            ##print('clss:',clss,flush=True, file=sys.stderr)
            if clss=='background':
                #add zeros as placeholder
                tensor_lab.append(torch.zeros(label[0].shape).type_as(label[0]))
                bkg=j
            else:
                tensor_lab.append(label[clss_to_idx[clss]])
        tensor_lab=torch.stack(tensor_lab,dim=0)
        #add to background the opposite of all other classes (seulement si un canal background existe)
        if bkg is not None:
            tensor_lab[bkg]=(tensor_lab.sum(dim=0)>0).type_as(tensor_lab[0])
        

        #now we can use the assign_labels function
        #to define the unknown voxels
    
        #convert to atlas format
        label_out,unk_channels,unk_channels_list=self.assign_labels(tensor_lab,idx)
        #sanity check: see if label_out matches label
        assert (torch.equal(label_out,label))
        
        return unk_channels_list


    def estimate_tumor_volume(self, idx, tumor_segment_crop):
        """
        ICH : lit le volume (volume_mm3 = ABC/2) et les diametres (diameter_mm_{1,2,3})
        DEJA calcules par report_to_rsuper_metadata.py, pour les lesions entierement
        contenues dans la region du crop (tumor_segment_crop). Contrairement a R-Super,
        on ne re-parse PAS 'Tumor Size (mm)' (colonne absente de nos metadonnees).
        Retourne toujours >=10 items (padding a 0) + un tenseur (N,3) de diametres (mm).
        A 1mm iso : mm3 = nombre de voxels (ce qu'attend la volume-loss).
        """
        _, tumor_dict = self.get_tumor_segment_labels(idx)
        if tumor_segment_crop is None or tumor_segment_crop in ('random', 'ventricle_ivh'):
            return [0]*10, torch.zeros((10, 3)).float()  # crop pas centre sur une region-lesion (ou mode ivh_presence)

        if tumor_segment_crop == 'ich_pseudo':
            # cas ANCRE : crop centre sur le pseudo-masque (lesion entiere dans le patch) -> cible
            # volume = TOTAL rapporte du cas (Vr = somme des volume_mm3), sans filtrage par structure.
            volumes, diameters = [], []
            for _, row in tumor_dict.iterrows():
                if str(row.get('Unknow Tumor Size', 'yes')).strip().lower() != 'no':
                    continue
                vol = row.get('volume_mm3', np.nan)
                if pd.isna(vol):
                    continue
                volumes.append(float(vol))
                d = [row.get('diameter_mm_1', np.nan), row.get('diameter_mm_2', np.nan), row.get('diameter_mm_3', np.nan)]
                diameters.append([float(x) if not pd.isna(x) else 0.0 for x in d])
            for _ in range(len(volumes), 10):
                volumes.append(0); diameters.append([0, 0, 0])
            return volumes, torch.tensor(diameters).float()

        if isinstance(tumor_segment_crop, str):
            tumor_segment_crop = [tumor_segment_crop]
        elif not isinstance(tumor_segment_crop, list):
            raise ValueError('tumor_segment_crop must be a list or a string.')

        # ICH : la region du rapport (Standardized Location) EST le nom du masque structure.
        col = 'Standardized Location'

        volumes = []
        diameters = []
        for _, row in tumor_dict.iterrows():
            # taille inconnue -> volume non supervisable (deja filtre par clean_ufo, on re-verifie)
            if str(row.get('Unknow Tumor Size', 'yes')).strip().lower() != 'no':
                continue
            location = row.get(col, None)
            if not isinstance(location, str) or location.strip().lower() in ('u', 'unmapped', 'nan', ''):
                continue
            locs = [l.strip() for l in location.split(' / ')]
            # la lesion ne compte que si TOUTES ses regions sont dans le crop (conservateur)
            if any(l not in tumor_segment_crop for l in locs):
                continue
            vol = row.get('volume_mm3', np.nan)
            if pd.isna(vol):
                continue
            volumes.append(float(vol))
            d = [row.get('diameter_mm_1', np.nan),
                 row.get('diameter_mm_2', np.nan),
                 row.get('diameter_mm_3', np.nan)]
            diameters.append([float(x) if not pd.isna(x) else 0.0 for x in d])

        for _ in range(len(volumes), 10):
            volumes.append(0)
            diameters.append([0, 0, 0])

        return volumes, torch.tensor(diameters).float()
    
    def SanityAssertOutput(self, tensor_lab, unk_channels_tensor,tumor_volumes_in_crop,chosen_segment_mask,
                            selected_tumor):
                                #tensor_lab, unk_channels_list, torch.tensor(tumor_volumes_in_crop).float(), chosen_segment_mask.float()
        classes=sorted(self.classes)
        #assert shapes
        assert len(tensor_lab.shape)==4 , 'tensor_lab must have 4 dimensions'
        assert tensor_lab.shape[0]==len(classes), 'Number of classes in tensor_lab (%i) does not match number of classes (%i)'%(tensor_lab.shape,len(classes))
        assert unk_channels_tensor.shape[0]==len(classes), f'Number of classes in unk_channels_tensor ({unk_channels_tensor.shape}) does not match number of classes ({len(classes)})'
        assert chosen_segment_mask.shape[0]==len(classes), f'Number of classes in chosen_segment_mask ({chosen_segment_mask.shape}) does not match number of classes ({len(classes)})'
        assert (tensor_lab.shape==unk_channels_tensor.shape) and (tensor_lab.shape==chosen_segment_mask.shape), f'tensor_lab, unk_channels_tensor and chosen_segment_mask must have the same shape. tensor_lab: %s, unk_channels_tensor: %s, tumor_volumes_in_crop: %s'%(tensor_lab.shape,unk_channels_tensor.shape,tumor_volumes_in_crop.shape)

        
        #save examples
        sample=os.path.basename(self.current_sample)
        for suf in ('_gt.npz', '_gt.npy', '.npz', '.npy'):
            if sample.endswith(suf):
                sample = sample[:-len(suf)]
                break
        if os.environ.get('RSUPER_SANITY') and self.counter<10:
            # debug : ne sauvegarde des labels nii.gz que si RSUPER_SANITY=1 (sinon lent +
            # ecrivait dans un chemin Alliance en dur -> PermissionError en local).
            if selected_tumor is not None and len(selected_tumor)>0:
                if isinstance(selected_tumor,list):
                    selected_tumor = selected_tumor[0]
                debug_save_labels(tensor_lab,sample+'_y_cropped_on_'+selected_tumor,self.classes)
                debug_save_labels(chosen_segment_mask,sample+'_chosen_segment_mask_cropped_on_'+selected_tumor,self.classes)
                debug_save_labels(unk_channels_tensor,sample+'_unk_voxels_cropped_on_'+selected_tumor,self.classes)
            else:
                debug_save_labels(tensor_lab,sample+'_y',self.classes)
                debug_save_labels(chosen_segment_mask,sample+'_chosen_segment_mask',self.classes)
                debug_save_labels(unk_channels_tensor,sample+'_unk_voxels',self.classes)
            self.counter+=1

        #assert that unk_channels_tensor and chosen_segment_mask are 0 for all non lesion classes
        # ICH : classes = 12 structures (toutes dans classes_UFO) + ich_lesion -> seule
        # ich_lesion "manque" cote UFO, et elle est deja captee par le test 'lesion'.
        missing_classes=set(classes)-set(self.classes_UFO)
        missing_classes=list(missing_classes)
        #print('Missing classes:', missing_classes,flush=True, file=sys.stderr)
        unk_cls=[]
        known_cls=[]
        for i,clss in enumerate(classes):
            if 'lesion' in clss.lower() or clss in missing_classes: 
                unk_cls.append(i)
            else:
                known_cls.append(i)
        if not unk_channels_tensor[known_cls].sum().item()==0:
            for i,clss in enumerate(classes,0):
                if i in unk_cls:
                    continue
                else:
                    if unk_channels_tensor[i].sum().item()!=0:
                        print('Class with unk voxels:',clss,'Sample is:',sample)
        assert unk_channels_tensor[known_cls].sum().item()==0
        assert chosen_segment_mask[known_cls].sum().item()==0

        #print('Assertions passed!',flush=True, file=sys.stderr)



        

        

def npy_to_nii(npy_path, nii_path, spacing=(1.0, 1.0, 1.0),labels=None):
    """
    Reads a .npy file, converts it to a SimpleITK image, 
    sets spacing, and saves as .nii.gz.

    :param npy_path:    Path to the input .npy file.
    :param nii_path:    Path to the output .nii.gz file.
    :param spacing:     Tuple or list specifying the (z, y, x) spacing. 
                        Default is (1.0, 1.0, 1.0).
    """
    # Load the NumPy array
    array = np.load(npy_path)
    #print('Shape of array:', array.shape)
    #squeeze
    array = array.squeeze()
    #print('Shape after squeeze:',array.shape)

    if labels is not None:
        #load yaml labels
        with open(labels, 'r') as f:
            labels = yaml.load(f, Loader=yaml.SafeLoader)
        #print('Yaml loaded')
        #sort
        labels = sorted(labels)
       #print('Labels:',labels)
       #print('Shape of array:',array.shape)
        if len(array.shape) == 4:
            #label
            if array.shape[0] < len(labels):
                #unpack
                array = np.unpackbits(array, axis=0)
                array = array[:len(labels)]
            os.makedirs(nii_path.replace('.nii.gz',''), exist_ok=True)
            for label in labels:
                #save each label
                sitk_image = sitk.GetImageFromArray(array[labels.index(label)])
                sitk_image.SetSpacing(spacing)
                sitk.WriteImage(sitk_image, os.path.join(nii_path.replace('.nii.gz',''),label+'.nii.gz'))
               #print('Saved:', os.path.join(nii_path.replace('.nii.gz',''),label+'.nii.gz'))
    else:
       #print('No labels provided, saving as a single volume')
        # Convert NumPy array to SimpleITK image
        sitk_image = sitk.GetImageFromArray(array)

        # Optionally set image spacing (if known)
        sitk_image.SetSpacing(spacing)

        # Write to .nii.gz
        sitk.WriteImage(sitk_image, nii_path)


def debug_save_labels(labels: torch.Tensor,
                      name='',
                      label_names = '/projects/bodymaps/Pedro/data/atlas_300_medformer_npy/list/label_names.yaml',
                      out_dir: str = os.path.join(DEBUG_OUTPUT_ROOT, "DatasetSanity"),
                      batch_idx: int = 0):
    """
    Saves each channel of the specified batch index in `labels` as a .nii.gz file.
    
    Args:
        labels (torch.Tensor): A tensor of shape (B, C, H, W, D).
        label_names_yaml (str): Path to a YAML file containing a list of label names.
                                The list will be sorted alphabetically and used
                                to name the channels.
        out_dir (str): Output directory to save the .nii.gz files. Defaults to "LossSanity".
        batch_idx (int): Which batch element to save. Defaults to 0.
    """
    import nibabel as nib
    # 1. Create output folder if it doesn't exist
    os.makedirs(out_dir, exist_ok=True)
    
    # 2. Load and sort label names
    if not isinstance(label_names, list):
        with open(label_names, "r") as f:
            label_names = yaml.safe_load(f)  # e.g. ["liver", "kidney", "pancreas", ...]
        
    label_names_sorted = sorted(label_names)  # sort alphabetically
    
    # 3. Basic shape check
    if len(labels.shape)==4:
        labels = labels.unsqueeze(0)
    assert len(labels.shape) == 5
    B, C, H, W, D = labels.shape
    assert batch_idx < B, f"batch_idx={batch_idx} is out of range for B={B}."
    assert C == len(label_names_sorted), (
        f"Number of channels (C={C}) does not match the number of label names "
        f"(={len(label_names_sorted)})."
    )
    
    # 4. Extract just the batch element we want
    #    This will have shape (C, H, W, D).
    label_slice = labels[batch_idx]
    
    # 5. Loop over channels, save each one as a nii.gz
    for c in range(C):
        # Move channel c to CPU numpy for saving
        channel_data = label_slice[c].detach().cpu().numpy()
        
        # Build a simple identity affine; if you have real metadata, replace it
        affine = np.eye(4, dtype=np.float32)
        
        # Convert to float32 (or int16, float64, etc.)
        channel_data = channel_data.astype(np.float32)
        
        # Create a NIfTI image
        nifti_img = nib.Nifti1Image(channel_data, affine)
        
        # Derive a filename from the label name
        channel_label_name = label_names_sorted[c]
        os.makedirs(os.path.join(out_dir, name), exist_ok=True)
        out_path = os.path.join(out_dir, f"{name}/{channel_label_name}.nii.gz")
        
        # Save
        nib.save(nifti_img, out_path)
        
    #print(f"Saved to {out_path}")
