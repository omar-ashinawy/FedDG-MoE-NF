# --- START OF FILE utils/domain_stats/offline/OfflineNFPrototypeTracker.py ---
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from tqdm import tqdm
import FrEIA.framework as Ff
import FrEIA.modules as Fm

class OfflineNFPrototypeTracker:
    def __init__(self, args):
        """
        Initialize offline domain statistics tracker using Normalizing Flow based prototypes.
        An NF is trained per domain. The prototype is NF_k^{-1}(0).
        Similarity is computed between test features and these prototypes,
        optionally scaling by variance like the original method.

        Args:
            args: Arguments containing site_list, feature_dim (implicitly),
                  and NF configuration (nf_coupling_layers, nf_hidden_dim, nf_train_epochs, nf_lr, nf_batch_size).
        """
        self.args = args
        self.num_domains = len(args.site_list)
        self.feature_dim = None  # Will be determined from first batch
        self.prototypes = None  # Will store NF_k^{-1}(0) for each domain k
        self.vars = None       # Optionally store variance for scaling
        self.nf_models = nn.ModuleList() # Store NF model for each domain
        self.fitted = [False] * self.num_domains

    def _build_nf_model(self, input_dim):
        """ Helper function to build a lightweight RealNVP model using FrEIA """

        model_type = self.args.nf_model_type
        if model_type == 'RealNVP':
            block = Fm.RNVPCouplingBlock
        elif model_type == 'GLOW':
            block = Fm.GLOWCouplingBlock
        elif model_type == 'GIN':
            block = Fm.GINCouplingBlock
        elif model_type == 'Spline':
            block = Fm.RationalQuadraticSpline
        else:
            raise ValueError(f"Unknown NF model type: {model_type}")

        nodes = [Ff.InputNode(input_dim, name='input')]
        for i in range(self.args.nf_coupling_layers):
            nodes.append(Ff.Node(nodes[-1],
                                  block,
                                  {'subnet_constructor': self._subnet_fc, 'clamp': 5.0},
                                  name=f'coupling_{i}'))
            nodes.append(Ff.Node(nodes[-1], Fm.PermuteRandom, {'seed': i}, name=f'permute_{i}')) # Add permutation
        nodes.append(Ff.OutputNode(nodes[-1], name='output'))

        return Ff.GraphINN(nodes)
    
    def _subnet_fc(self, c_in, c_out):
        """ Helper function for RealNVP subnets """
        # Simple MLP for the subnet, adjust hidden dim as needed
        return nn.Sequential(nn.Linear(c_in, self.args.nf_hidden_dim), nn.ReLU(),
                             nn.Linear(self.args.nf_hidden_dim, c_out))

    def refit(self, features, domain_id):
        """
        Train the Normalizing Flow for the domain and compute the prototype NF_k^{-1}(0).
        Assumes features are already in shape [num_samples, feature_dim].

        Args:
            features: All features for this domain, shape [num_samples, feature_dim].
            domain_id: Domain identifier.
        """
        with torch.enable_grad(): # Ensure gradients are enabled for training NF
            if not features.is_cuda:
                features = features.cuda()

            # First fit - determine dimensions and initialize storage/models
            if self.prototypes is None:
                self.feature_dim = features.shape[1]
                self.prototypes = torch.zeros(self.num_domains, self.feature_dim).cuda()
                self.vars = torch.ones(self.num_domains, self.feature_dim).cuda() # Initialize vars too
                # Build NF models for all domains at once
                for _ in range(self.num_domains):
                    self.nf_models.append(self._build_nf_model(self.feature_dim).cuda())

            # --- Train the Normalizing Flow ---
            # for i in range(self.num_domains):
            #     print(f"Domain {i} NF model parameters:")
            #     print(self.nf_models[i].parameters())
            #     print(f"Domain {i} NF model structure:")
            #     print(self.nf_models[i])

            # For the current domain, use the corresponding NF model
            nf_model = self.nf_models[domain_id]
            nf_model.train()
            optimizer = optim.Adam(nf_model.parameters(), 
                                   lr=self.args.nf_lr,
                                   weight_decay=self.args.nf_weight_decay)

            dataset = TensorDataset(features)
            dataloader = DataLoader(dataset, batch_size=self.args.nf_batch_size, shuffle=True)

            print(f"Training NF for domain {self.args.site_list[domain_id]} (ID: {domain_id})...")
            tbar = tqdm(range(self.args.nf_train_epochs), desc=f"NF Train Domain {domain_id}")
            for epoch in tbar:
                epoch_loss = 0.0
                for (batch_features,) in dataloader:
                    batch_features = batch_features.cuda()
                    optimizer.zero_grad()

                    # Forward pass: x -> z
                    z, log_jac_det = nf_model(batch_features)

                    # Negative Log-Likelihood (NLL) loss for standard Gaussian target
                    # log p(z) - log|det J| = -0.5 * ||z||^2 - log|det J| (+ constant)
                    # Minimize NLL = 0.5 * ||z||^2 - log|det J|
                    loss = (0.5 * torch.sum(z**2, dim=1) - log_jac_det).mean()

                    loss.backward()
                    optimizer.step()
                    epoch_loss += loss.item()

                avg_loss = epoch_loss / len(dataloader)
                tbar.set_postfix({"NF Loss": f"{avg_loss:.4f}"})
                if epoch % 10 == 0: # Log less frequently
                     print(f"  Epoch {epoch+1}/{self.args.nf_train_epochs}, NF Loss: {avg_loss:.4f}")


        # --- Compute Prototype and Variance ---
        with torch.no_grad():
            nf_model.eval()
            # Compute prototype: z=0 -> x using inverse pass (rev=True)
            # Input to inverse is z, output is x
            zero_latent = torch.zeros(1, self.feature_dim).cuda()
            prototype, _ = nf_model(zero_latent, rev=True) # Ignore inverse log_jac_det
            self.prototypes[domain_id] = prototype.squeeze(0)

            # Calculate and store variance (like the original tracker)
            self.vars[domain_id] = torch.var(features, dim=0, unbiased=True)
            # Ensure numerical stability
            self.vars[domain_id] = torch.clamp(self.vars[domain_id], min=1e-5)

            self.fitted[domain_id] = True
            print(f"NF training complete and prototype computed for domain {self.args.site_list[domain_id]}.")


    def get_domain_weights(self, features):
        """
        Compute raw domain similarities using the NF-derived prototypes.
        Features can be optionally normalized by the domain's standard deviation before
        computing cosine similarity.

        Args:
            features: Input features of shape [batch_size, feature_dim]

        Returns:
            Raw similarity scores without softmax normalization, shape [batch_size, num_domains]
        """
        if self.prototypes is None:
            raise RuntimeError("Tracker not fitted. Call refit() first.")

        if not features.is_cuda:
            features = features.cuda()

        batch_size = features.size(0)
        similarities = torch.zeros(batch_size, self.num_domains).cuda()

        for domain_id in range(self.num_domains):
            if self.fitted[domain_id]:
                prototype = self.prototypes[domain_id]

                # --- Apply Scaling (Consistent with OfflineCosineMuVarTracker) ---
                domain_std = torch.sqrt(self.vars[domain_id])
                # Option 1: Scale both features and prototype (like paper seems to imply for mean)
                normalized_features = features / (domain_std + 1e-5)
                normalized_prototype = prototype / (domain_std + 1e-5)
                # Option 2: Only scale features (less justified but might work)
                # normalized_features = features / (domain_std + 1e-5)
                # normalized_prototype = prototype
                # Option 3: No scaling (simplest, relies solely on NF prototype)
                # normalized_features = features
                # normalized_prototype = prototype
                # -------------------------------------------------------------

                similarities[:, domain_id] = F.cosine_similarity(
                    normalized_features,
                    normalized_prototype.unsqueeze(0), # Ensure prototype is broadcastable
                    dim=1
                )
            else:
                # If a domain hasn't been fitted yet (e.g., during first comm round), assign zero similarity
                similarities[:, domain_id] = torch.zeros(batch_size).cuda()

        # Return raw similarities - normalization/softmax happens later
        return similarities

# --- END OF FILE utils/domain_stats/offline/OfflineNFPrototypeTracker.py ---