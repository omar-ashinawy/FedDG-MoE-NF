import os
import torch
from data.meta_dataset import MetaDataset  # Assuming you have this file
from torchvision import transforms
from configs.default import vlcs_path  # Assuming you have this file
import random

vlcs_name_dict = {
    'c': 'CALTECH',
    'l': 'LABELME',
    's': 'SUN',
    'v': 'PASCAL'  # Changed to match the directory names
}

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


class VLCS_SingleDomain():
    def __init__(self, root_path=vlcs_path, domain_name='c', split='train', train_transform=None, seed=0):
        self.domain_name = domain_name
        assert domain_name in vlcs_name_dict.keys(), 'domain_name must be in {}'.format(vlcs_name_dict.keys())
        self.root_path = root_path
        self.domain = vlcs_name_dict[domain_name]
        self.domain_label = list(vlcs_name_dict.keys()).index(domain_name)

        self.split = split
        assert self.split in ['train', 'crossval', 'test'], 'split must be train, val or test'
        # No more txt_path. Data loading happens directly.

        if train_transform is not None:
            self.transform = train_transform
        else:
            self.transform = transform_test
        self.seed = seed

        self.imgs, self.labels = self.load_data()  # Load data directly

        self.dataset = MetaDataset(self.imgs, self.labels, self.domain_label, self.transform)

    def load_data(self):
        """Loads image paths and labels directly from the directory structure."""
        imgs = []
        labels = []
        domain_path = os.path.join(self.root_path, self.domain)
        split_path = os.path.join(domain_path, self.split)  # Use the split directly

        for label_idx, class_name in enumerate(sorted(os.listdir(split_path))):
            class_path = os.path.join(split_path, class_name)
            if os.path.isdir(class_path):
                for file_name in os.listdir(class_path):
                    if file_name.lower().endswith(('.png', '.jpg', '.jpeg', '.gif', '.bmp')):
                        file_path = os.path.join(class_path, file_name)
                        imgs.append(file_path)
                        labels.append(label_idx)

        #  Split train into train and val (80/20 split, as in original paper for cross-validation)
        if self.split == 'train':
            combined = list(zip(imgs, labels))
            random.Random(self.seed).shuffle(combined)  # Use Random object for reproducibility
            imgs[:], labels[:] = zip(*combined)
            split_idx = int(0.9 * len(imgs))
            train_imgs, val_imgs = imgs[:split_idx], imgs[split_idx:]
            train_labels, val_labels = labels[:split_idx], labels[split_idx:]
            #return train_imgs, train_labels
            self.imgs = train_imgs
            self.labels= train_labels

        elif self.split == 'crossval':
            combined = list(zip(imgs, labels))
            random.Random(self.seed).shuffle(combined)
            imgs, labels = zip(*combined)
            split_idx = int(0.9 * len(imgs))
            train_imgs, val_imgs = imgs[:split_idx], imgs[split_idx:]
            train_labels, val_labels = labels[:split_idx], labels[split_idx:]
            self.imgs = val_imgs
            self.labels= val_labels


        return imgs, labels



class VLCS_FedDG():
    def __init__(self, test_domain='c', batch_size=16, test_batch_size=8, seed=0):
        self.batch_size = batch_size
        self.test_batch_size = test_batch_size
        self.domain_list = list(vlcs_name_dict.keys())
        self.test_domain = test_domain
        self.train_domain_list = self.train_domain_list = [d for d in self.domain_list if d != test_domain]
        self.seed = seed

        self.site_dataset_dict = {}
        self.site_dataloader_dict = {}

        for domain_name in self.domain_list:
             # Determine splits based on whether it's the test domain
            if domain_name == self.test_domain:
              train_split = 'train'
              test_split = 'test'
              val_split = 'crossval'
            else:
              train_split = 'train'
              val_split = 'crossval'
              test_split = 'test'

            dataset_dict = {
              'train': VLCS_SingleDomain(domain_name=domain_name, split=train_split, train_transform=transform_train, seed=seed).dataset,
              'crossval': VLCS_SingleDomain(domain_name=domain_name, split=val_split, train_transform=transform_test, seed=seed).dataset,
              'test': VLCS_SingleDomain(domain_name=domain_name, split=test_split, train_transform=transform_test, seed=seed).dataset,
                }
            dataloader_dict = {
                'train': torch.utils.data.DataLoader(dataset_dict['train'], batch_size=batch_size, shuffle=True),
                'crossval': torch.utils.data.DataLoader(dataset_dict['crossval'], batch_size=batch_size, shuffle=False),
                'test': torch.utils.data.DataLoader(dataset_dict['test'], batch_size=test_batch_size, shuffle=False)
            }

            self.site_dataloader_dict[domain_name] = dataloader_dict
            self.site_dataset_dict[domain_name] = dataset_dict


        self.test_dataset = self.site_dataset_dict[self.test_domain]['test']
        self.test_dataloader = self.site_dataloader_dict[self.test_domain]['test']


    def GetData(self):
        return self.site_dataloader_dict, self.site_dataset_dict


# Example Usage (and testing)
# if __name__ == '__main__':
#     # Create a Federated Dataset
#     vlcs_fed_dg = VLCS_FedDG(test_domain='v', seed=42)  # Use a consistent seed
#     data_loaders, datasets = vlcs_fed_dg.GetData()

#     # Access a specific domain's data loader
#     train_loader_caltech = data_loaders['c']['train']

#     # Iterate through a batch
#     for batch_idx, (data, target, domain) in enumerate(train_loader_caltech):
#         print(f"Batch {batch_idx}: Data shape: {data.shape}, Target shape: {target.shape}, Domain: {domain}")
#         break  # Just print the first batch

#     #check val split
#     val_loader_caltech = data_loaders['c']['val']

#     # Iterate through a batch
#     for batch_idx, (data, target, domain) in enumerate(val_loader_caltech):
#         print(f"VAL Batch {batch_idx}: Data shape: {data.shape}, Target shape: {target.shape}, Domain: {domain}")
#         break  # Just print the first batch

#     #check test split of test domain
#     test_loader_caltech = data_loaders['v']['test']

#     # Iterate through a batch
#     for batch_idx, (data, target, domain) in enumerate(test_loader_caltech):
#         print(f"Test Batch {batch_idx}: Data shape: {data.shape}, Target shape: {target.shape}, Domain: {domain}")
#         break  # Just print the first batch

#     #check train split of test domain
#     test_loader_caltech = data_loaders['v']['train']

#     # Iterate through a batch
#     for batch_idx, (data, target, domain) in enumerate(test_loader_caltech):
#         print(f"Train Batch {batch_idx}: Data shape: {data.shape}, Target shape: {target.shape}, Domain: {domain}")
#         break  # Just print the first batch
