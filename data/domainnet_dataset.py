import os
import torch
from data.meta_dataset import MetaDataset 
from torchvision import transforms
from configs.default import domainnet_path  
import random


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

domainnet_name_dict = {
    'c': 'clipart',
    'i': 'infograph',
    'p': 'painting',
    'q': 'quickdraw',
    'r': 'real',
    's': 'sketch',
}

# We'll use the standard train/val/test splits
#split_dict = {  # Not strictly necessary, as we read split files
#    'train': 'train',
#    'val': 'val',
#     'test': 'test',
#}

class DomainNet_SingleDomain():
    def __init__(self, root_path=domainnet_path, domain_name='c', split='train', train_transform=None, seed=0):
        self.domain_name = domain_name
        assert domain_name in domainnet_name_dict.keys(), 'domain_name must be in {}'.format(domainnet_name_dict.keys())
        self.root_path = root_path  # Keep root as the main DomainNet path
        self.domain = domainnet_name_dict[domain_name]
        self.domain_label = list(domainnet_name_dict.keys()).index(domain_name)

        self.split = split
        assert self.split in ['train', 'val', 'test'], 'split must be train, val or test'

        if train_transform is not None:
            self.transform = train_transform
        else:
            self.transform = transform_test

        self.seed = seed


        # Construct the split file path
        if self.split == 'train':
            self.split_file = os.path.join(self.root_path, f"{self.domain}_train.txt")
        elif self.split == 'val':
            self.split_file = os.path.join(self.root_path, f"{self.domain}_test.txt")
        elif self.split == 'test':
            self.split_file = os.path.join(self.root_path, f"{self.domain}_label.txt")

        self.imgs, self.labels = self.read_txt(self.split_file)  # Use the split file

        self.dataset = MetaDataset(self.imgs, self.labels, self.domain_label, self.transform)


    def read_txt(self, txt_path):
        """Reads image paths and labels from a DomainNet-style txt file."""
        imgs = []
        labels = []
        with open(txt_path, 'r') as f:
            for line in f:
                line = line.strip().split()
                image_path = line[0]
                label = int(line[-1])  # Label is the last element

                #  Construct the *full* image path by joining with the root_path
                full_image_path = os.path.join(self.root_path, image_path)
                imgs.append(full_image_path)
                labels.append(label)

        return imgs, labels


class DomainNet_FedDG():
    def __init__(self, test_domain='c', batch_size=16, test_batch_size=8, seed=0):
        self.batch_size = batch_size
        self.test_batch_size = test_batch_size
        self.domain_list = list(domainnet_name_dict.keys())
        self.test_domain = test_domain
        self.train_domain_list = [d for d in self.domain_list if d != test_domain]
        self.seed= seed

        self.site_dataset_dict = {}
        self.site_dataloader_dict = {}
        for domain_name in self.domain_list:
            # Determine splits based on whether it's the test domain
            train_split = 'train'
            test_split = 'test'
            val_split = 'val'
            dataset_dict = {
              'train': DomainNet_SingleDomain(domain_name=domain_name, split=train_split, train_transform=transform_train, seed=seed).dataset,
              'val': DomainNet_SingleDomain(domain_name=domain_name, split=val_split, train_transform=transform_test, seed=seed).dataset,
              'test': DomainNet_SingleDomain(domain_name=domain_name, split=test_split, train_transform=transform_test, seed=seed).dataset,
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
