# --- START OF MODIFIED train.py ---

import os
import sys
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import argparse
from network.get_network import GetNetwork, feats_extractor
from torch.utils.tensorboard.writer import SummaryWriter
from data.officehome_dataset import OfficeHome_FedDG
from utils.classification_metric import Classification
from utils.log_utils import *
from utils.fed_merge import Cal_Weight_Dict, FedAvg, FedUpdate
from utils.trainval_func import site_evaluation, feddgmoe_site_train, feddgmoe_testsite_eval, GetFedModel, SaveCheckPoint
import torch.nn.functional as F
from tqdm import tqdm
import torch

from utils.domain_stats.online.online_cosine import OnlineCosineTracker
from utils.domain_stats.online.online_gmm import OnlineGMMTracker
from utils.domain_stats.online.online_gaussian import OnlineGaussianTracker

from utils.domain_stats.offline.offline_gmm import OfflineGMMTracker
from utils.domain_stats.offline.offline_mahalanobis import OfflineMahalanobisTracker
from utils.domain_stats.offline.offline_cosine import OfflineCosineTracker, OfflineCosineMuVarTracker

# +++ Import the new tracker +++
from utils.domain_stats.offline.offline_nf import OfflineNFPrototypeTracker

def collect_online_stats(model, dataloader, domain_stats, domain_id, args):
    """
    Collect online statistics for a domain using the provided dataloader.
    Note: online collection saves memory (no need to store all features at once).
    """
    model.eval() # Ensure model is in eval mode for feature extraction
    with torch.no_grad():
        for inputs, _, _ in dataloader:
            # Pass the featurizer part of the model
            features = feats_extractor(inputs.cuda(), model[0], avg_tokens=args.avg_tokens, num_layers=args.num_layers)
            domain_stats.update(features, domain_id)
    model.train() # Return model to train mode if needed later

def collect_offline_stats(model, dataloader, domain_stats, domain_id, args):
    """
    Collect offline statistics for a domain. Refits from scratch.
    """
    model.eval() # Ensure model is in eval mode for feature extraction
    all_features = []
    with torch.no_grad():
        print(f"Collecting features for offline stats (Domain {args.site_list[domain_id]})...")
        for inputs, _, _ in tqdm(dataloader, desc=f"Feature Collect {domain_id}"):
            # Pass the featurizer part of the model
            features = feats_extractor(inputs.cuda(), model[0], avg_tokens=args.avg_tokens, num_layers=args.num_layers)
            all_features.append(features.cpu()) # Move to CPU to save GPU memory if large dataset
    all_features = torch.cat(all_features, dim=0)
    print(f"Collected {all_features.shape[0]} features with dimension {all_features.shape[1]}.")
    domain_stats.refit(all_features, domain_id)  # Call the refit method
    model.train() # Return model to train mode

def get_argparse():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default='officehome', choices=['officehome'], help='Name of dataset')
    parser.add_argument("--model", type=str, default='clip_moe',
                        choices=['resnet18', 'resnet50', 'clip', 'clip_moe', 'clip_moe_layers'], help='model name')
    parser.add_argument("--test_domain", type=str, default='p',
                        choices=['p', 'a', 'c', 'r'], help='the domain name for testing')
    parser.add_argument('--num_classes', help='number of classes default 65', type=int, default=65)
    parser.add_argument('--batch_size', help='batch_size', type=int, default=64)
    parser.add_argument('--test_batch_size', help='test_batch_size', type=int, default=32)
    parser.add_argument('--local_epochs', help='epochs number', type=int, default=10)
    parser.add_argument('--comm', help='epochs number', type=int, default=5)
    parser.add_argument('--lr', help='learning rate', type=float, default=0.001)
    parser.add_argument("--lr_policy", type=str, default='step', choices=['step'],
                        help="learning rate scheduler policy")

    ## tracker args
    parser.add_argument('--domain_tracker', help='Which domain stats tracker to use', type=str, default='offline_nf_prototype', # <<< Default to new tracker
                        choices=['offline_cosine_muvar', 'offline_nf_prototype', # Add new choice
                                 'online_gaussian', 'online_cosine', 'online_gmm',
                                 'offline_gmm', 'offline_mahalanobis', 'offline_cosine'])
    parser.add_argument('--avg_tokens', help='Average token features instead of leaving them flat (i.e token_dim * n_tokens)', action='store_true')
    parser.add_argument('--num_layers', help='Number of layers to extract features from', type=int, default=4) # Default was 4 in paper code? Match it.

    ### GMM args (Keep for other trackers)
    parser.add_argument('--gmm_num_components', help='Number of components for GMM tracker', type=int, default=3)
    parser.add_argument('--gmm_covariance_type', help='Covariance type for GMM', type=str, default='diag',
                        choices=['full', 'tied', 'diag', 'spherical'])

    # +++ NF Tracker Specific Args +++
    parser.add_argument('--nf_coupling_layers', help='Number of coupling layers in NF', type=int, default=4)
    parser.add_argument('--nf_hidden_dim', help='Hidden dimension for NF subnets', type=int, default=256)
    parser.add_argument('--nf_train_epochs', help='Epochs to train NF per domain', type=int, default=10) # Adjust as needed
    parser.add_argument('--nf_lr', help='Learning rate for NF training', type=float, default=1e-4) # Adjust as needed
    parser.add_argument('--nf_batch_size', help='Batch size for NF training', type=int, default=128) # Adjust as needed
    parser.add_argument('--nf_weight_decay', help='Weight decay for NF training', type=float, default=1e-5) # Adjust as needed
    parser.add_argument('--nf_model_type', help='Type of NF model to use', type=str, default='RealNVP', 
                        choices=['RealNVP', 'GLOW', 'GIN', 'Spline'])
    # parser.add_argument('--nf_num_samples', help='Number of samples for NF training', type=int, default=1000) # Adjust as needed

    ### test time eval args
    parser.add_argument('--batch_agg_type', type=str, default='pre_similarity',
                      choices=['pre_similarity', 'post_similarity'],
                      help='How to aggregate batch features: pre_similarity averages features before computing similarities, post_similarity computes similarities per sample then averages')
    parser.add_argument('--log_similarities', help='Log similarity weights during evaluation', action='store_true')
    parser.add_argument('--inv_temp', help='1 / T for similarity softmax scaling', type=float, default=2.0) # Used by both trackers

    # misc args
    parser.add_argument('--note', help='note of experimental settings', type=str, default='feddg_moe_nfproto') # <<< Update note
    parser.add_argument('--display', help='display in controller', action='store_true')
    return parser.parse_args()

def main():
    '''log part'''
    file_name = 'fedavg_'+os.path.split(__file__)[1].replace('.py', '')
    args = get_argparse()
    log_dir, tensorboard_dir = Gen_Log_Dir(args, file_name=file_name)
    log_ten = SummaryWriter(log_dir=tensorboard_dir)
    log_file = Get_Logger(file_name=log_dir + 'train.log', display=args.display)
    Save_Hyperparameter(log_dir, args)

    '''dataset and dataloader'''
    dataobj = OfficeHome_FedDG(test_domain=args.test_domain, batch_size=args.batch_size, test_batch_size=args.test_batch_size)
    dataloader_dict, dataset_dict = dataobj.GetData()
    args.site_list = dataobj.train_domain_list # Store site list in args for tracker init

    '''model'''
    metric = Classification()
    # Note: GetFedModel returns the nn.Sequential(featurizer, classifier)
    # We often need just the featurizer (model[0]) for stats collection
    global_model, model_dict, optimizer_dict, scheduler_dict = GetFedModel(args, args.num_classes)
    weight_dict = Cal_Weight_Dict(dataset_dict, site_list=dataobj.train_domain_list)


    ''' Domain Statistics Tracking'''
    # --- Updated Tracker Initialization ---
    if args.domain_tracker == 'online_gaussian':
        # Need to know feature_dim beforehand or handle lazy init
        # Example: Assuming ViT-Base feature dim 768 if num_layers=1
        feat_dim = 768 * args.num_layers if not args.avg_tokens else 768 # Estimate feature dim
        domain_stats = OnlineGaussianTracker(feature_dim=feat_dim, num_domains=len(dataobj.train_domain_list))
        log_file.info('Using Online Gaussian Tracker')
    elif args.domain_tracker == 'offline_cosine_muvar':
        domain_stats = OfflineCosineMuVarTracker(args)
        log_file.info('Using Offline Cosine MuVar Tracker')
    # +++ Add case for the new tracker +++
    elif args.domain_tracker == 'offline_nf_prototype':
        domain_stats = OfflineNFPrototypeTracker(args)
        log_file.info(f'Using Offline NF Prototype Tracker (Layers: {args.nf_coupling_layers}, Hidden: {args.nf_hidden_dim}, Epochs: {args.nf_train_epochs})')
    # (Keep other tracker options as before)
    elif args.domain_tracker == 'online_cosine':
         # Need lazy init or feature dim estimate
        domain_stats = OnlineCosineTracker(num_domains=len(dataobj.train_domain_list))
        log_file.info('Using Online Cosine Tracker')
    elif args.domain_tracker == 'online_gmm':
         # Need lazy init or feature dim estimate
        feat_dim = 768 * args.num_layers if not args.avg_tokens else 768
        domain_stats = OnlineGMMTracker(feature_dim=feat_dim, num_domains=len(dataobj.train_domain_list))
        log_file.info('Using Online GMM Tracker')
    elif args.domain_tracker == 'offline_gmm':
        domain_stats = OfflineGMMTracker(args)
        log_file.info(f'Using Offline GMM Tracker with {args.gmm_num_components} components and {args.gmm_covariance_type} covariance')
    elif args.domain_tracker == 'offline_mahalanobis':
         # Need lazy init or feature dim estimate
        feat_dim = 768 * args.num_layers if not args.avg_tokens else 768
        domain_stats = OfflineMahalanobisTracker(feature_dim=feat_dim, num_domains=len(dataobj.train_domain_list))
        log_file.info('Using Offline Mahalanobis Tracker')
    elif args.domain_tracker == 'offline_cosine':
         # Need lazy init or feature dim estimate
        feat_dim = 768 * args.num_layers if not args.avg_tokens else 768
        domain_stats = OfflineCosineTracker(feature_dim=feat_dim, num_domains=len(dataobj.train_domain_list))
        log_file.info('Using Offline Cosine Tracker')
    else:
        raise ValueError(f"Unknown domain tracker: {args.domain_tracker}")
    # --- End of Tracker Initialization ---


    # Simplified stats collection function selection (remains the same logic)
    collect_stats = collect_offline_stats if 'offline_' in args.domain_tracker else collect_online_stats


    FedUpdate(model_dict, global_model) # Initialize client models
    best_val = 0.
    for i in range(args.comm): # Train for args.comm rounds
        # --- Client Training and Stats Update Loop ---
        log_file.info(f"--- Communication Round {i+1}/{args.comm} ---")
        FedUpdate(model_dict, global_model) # Sync clients with global model before local training

        # Store state dicts before training this round (needed for test eval if using latest client models)
        current_round_model_dict_state = {name: model.state_dict() for name, model in model_dict.items()}

        for domain_id, domain_name in enumerate(dataobj.train_domain_list):
            log_file.info(f"Training {domain_name}...")
            # Train Domain[i] locally
            feddgmoe_site_train(i, domain_name, args, model_dict[domain_name], optimizer_dict[domain_name],
                      scheduler_dict[domain_name], dataloader_dict[domain_name]['train'], log_ten, metric)

            log_file.info(f"Updating stats for {domain_name}...")
            # Update Domain [i] Statistics using its newly trained model
            # We use the 'train' dataloader again to collect stats on the distribution it just trained on
            collect_stats(model_dict[domain_name], dataloader_dict[domain_name]['train'], domain_stats, domain_id, args)

            # Optional: Val Domain[i] using its own model *before* aggregation
            # site_evaluation(i, domain_name, args, model_dict[domain_name], dataloader_dict[domain_name]['val'], log_file, log_ten, metric, note='before_fed')

        # --- Aggregation ---
        log_file.info(f"Aggregating models (FedAvg)...")
        FedAvg(model_dict, weight_dict, global_model) # Aggregates into global_model

        # --- Evaluation ---
        log_file.info(f"Evaluating...")
        fed_val = 0.
        # Evaluate global model on validation sets of training domains
        for domain_name in dataobj.train_domain_list:
            results_dict = site_evaluation(i + 1, domain_name, args, global_model, dataloader_dict[domain_name]['val'], log_file, log_ten, metric, note='after_fed_val')
            fed_val+= results_dict['acc'] * weight_dict[domain_name] # Use validation accuracy for saving best model
        log_file.info(f'Round {i+1} Average Val Acc (Global Model): {fed_val*100:.2f}%')

        # Save best model based on average validation accuracy
        if fed_val >= best_val:
            best_val = fed_val
            SaveCheckPoint(args, global_model, i + 1, os.path.join(log_dir, 'checkpoints'), note='best_val_model')
            # Also save the client models *from this round* that led to the best global model
            temp_model_dict_best = {}
            for dn in dataobj.train_domain_list:
                 # Need to load the state dict from *before* FedAvg, but *after* training
                 temp_model,_ = GetNetwork(args, args.num_classes) # Create temp model structure
                 temp_model.load_state_dict(current_round_model_dict_state[dn])
                 temp_model_dict_best[dn] = temp_model
                 SaveCheckPoint(args, temp_model_dict_best[dn], i + 1, os.path.join(log_dir, 'checkpoints'), note=f'best_val_{dn}_model')

            log_file.info(f'Best validation model saved! Best Avg Val Acc: {best_val*100:.2f}%')

        # Evaluate on the Test Domain using FedDG-MoE logic
        # Create a temporary dict with models loaded from the current round's state dicts
        # This ensures we use the client adapters corresponding to the collected stats
        temp_model_dict_eval = {}
        for dn in dataobj.train_domain_list:
             temp_model_eval,_ = GetNetwork(args, args.num_classes) # Create temp model structure
             temp_model_eval.load_state_dict(current_round_model_dict_state[dn])
             temp_model_dict_eval[dn] = temp_model_eval.cuda() # Ensure it's on GPU for eval

        feddgmoe_testsite_eval(i + 1, args.test_domain, args, global_model, dataloader_dict[args.test_domain]['test'],
                         log_file, log_ten, metric, note='test_domain', model_dict=temp_model_dict_eval, domain_stats=domain_stats)

    # --- Final Save ---
    log_file.info("Training finished. Saving last models.")
    SaveCheckPoint(args, global_model, args.comm, os.path.join(log_dir, 'checkpoints'), note='last_model')
    # Save the final state of client models after the last round of training
    final_round_model_dict_state = {name: model.state_dict() for name, model in model_dict.items()}
    for domain_name in dataobj.train_domain_list:
        temp_model_final,_ = GetNetwork(args, args.num_classes) # Create temp model structure
        temp_model_final.load_state_dict(final_round_model_dict_state[domain_name])
        SaveCheckPoint(args, temp_model_final, args.comm, os.path.join(log_dir, 'checkpoints'), note=f'last_{domain_name}_model')

if __name__ == '__main__':
    main()

# --- END OF MODIFIED train.py ---
