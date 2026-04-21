import os
import torch
from data.meta_dataset import MetaDataset  # Assuming you have this
from torchvision import transforms
from configs.default import pacs_path  # Assuming you have this file

import random

# Assuming you have a pacs_path defined somewhere. 

transform_train = transforms.Compose(
    [transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
     transforms.RandomHorizontalFlip(),
     transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.4),
     transforms.RandomGrayscale(),
     transforms.ToTensor(),
     transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
     ])

transform_test = transforms.Compose(
    [transforms.Resize([224, 224]),
     transforms.ToTensor(),
     transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
     ])

pacs_name_dict = {
    'p': 'photo',
    'a': 'art_painting',
    'c': 'cartoon',
    's': 'sketch',
}

# No more split_dict. We'll handle splitting internally.


class PACS_SingleDomain():
    def __init__(self, root_path=pacs_path, domain_name='p', split='train', train_transform=None, seed=0):
        if domain_name in pacs_name_dict.keys():
            self.domain_name = pacs_name_dict[domain_name]
            self.domain_label = list(pacs_name_dict.keys()).index(domain_name)
        else:
            raise ValueError('domain_name should be in p a c s')

        self.root_path = os.path.join(root_path, self.domain_name) # Directly use domain name
        self.split = split
        assert self.split in ['train', 'val', 'test'], "split must be 'train', 'val', or 'test'"

        if train_transform is not None:
            self.transform = train_transform
        else:
            self.transform = transform_test

        self.seed = seed
        self.imgs, self.labels = self.load_and_split_data()  # Load and split
        self.dataset = MetaDataset(self.imgs, self.labels, self.domain_label, self.transform)

    def load_and_split_data(self):
        """Loads data from the directory structure and performs train/val/test split."""
        imgs = []
        labels = []

        #  Iterate through classes, then images within each class.
        for label_idx, class_name in enumerate(sorted(os.listdir(self.root_path))):
             class_path = os.path.join(self.root_path, class_name)
             if os.path.isdir(class_path):  # Make sure it's a directory
                for file_name in os.listdir(class_path):
                    if file_name.lower().endswith(('.png', '.jpg', '.jpeg', '.gif', '.bmp')): # image files
                        file_path = os.path.join(class_path, file_name)
                        imgs.append(file_path)
                        labels.append(label_idx)

        # Now, split the data based on the 'split' parameter (train, val, or test)
        if self.split in ('train', 'val'):
             # Combine, shuffle, and split (80/20 for train/val)
             combined = list(zip(imgs, labels))
             random.Random(self.seed).shuffle(combined) # Use Random for reproducibility
             imgs[:], labels[:] = zip(*combined)

             split_idx = int(0.9 * len(imgs))
             train_imgs, val_imgs = imgs[:split_idx], imgs[split_idx:]
             train_labels, val_labels = labels[:split_idx], labels[split_idx:]

             if self.split == 'train':
                return train_imgs, train_labels
             else:  # self.split == 'val'
                return val_imgs, val_labels
        else:  # self.split == 'test'
            return imgs, labels

class PACS_FedDG():
    def __init__(self, test_domain='p', batch_size=16, test_batch_size=8, seed=0):
        self.batch_size = batch_size
        self.test_batch_size = test_batch_size
        self.domain_list = list(pacs_name_dict.keys())
        self.test_domain = test_domain
        self.train_domain_list = [d for d in self.domain_list if d != test_domain]
        self.seed = seed


        self.site_dataset_dict = {}
        self.site_dataloader_dict = {}
        for domain_name in self.domain_list:
             # Determine splits based on whether it's the test domain
            if domain_name == self.test_domain:
              train_split = 'train'
              test_split = 'test'
              val_split = 'val'
            else:
              train_split = 'train'
              val_split = 'val'
              test_split = 'test'

            dataset_dict = {
              'train': PACS_SingleDomain(domain_name=domain_name, split=train_split, train_transform=transform_train, seed=seed).dataset,
              'val': PACS_SingleDomain(domain_name=domain_name, split=val_split, train_transform=transform_test, seed=seed).dataset,
              'test': PACS_SingleDomain(domain_name=domain_name, split=test_split, train_transform=transform_test, seed=seed).dataset,
                }
            dataloader_dict = {
                'train': torch.utils.data.DataLoader(dataset_dict['train'], batch_size=batch_size, shuffle=True),
                'val': torch.utils.data.DataLoader(dataset_dict['val'], batch_size=batch_size, shuffle=False),
                'test': torch.utils.data.DataLoader(dataset_dict['test'], batch_size=test_batch_size, shuffle=False)
            }

            self.site_dataloader_dict[domain_name] = dataloader_dict
            self.site_dataset_dict[domain_name] = dataset_dict

        self.test_dataset = self.site_dataset_dict[self.test_domain]['test']
        self.test_dataloader = self.site_dataloader_dict[self.test_domain]['test']


    def GetData(self):
        return self.site_dataloader_dict, self.site_dataset_dict