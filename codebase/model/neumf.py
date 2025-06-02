import torch
import torch.nn as nn
import torch.nn.functional as F

class NeuralMF(nn.Module):
    def __init__(
        self,
        num_users: int,
        num_items: int,
        gmf_dim: int = 16,
        mlp_layers: list = [64, 32, 16, 8]
    ):
        super(NeuralMF, self).__init__()

        self.gmf_dim = gmf_dim
        self.mlp_dim = mlp_layers[0] // 2  # Half for user, half for item

        # GMF embeddings (linear path)
        self.user_embedding_gmf = nn.Embedding(num_users, gmf_dim)
        self.item_embedding_gmf = nn.Embedding(num_items, gmf_dim)

        # MLP embeddings (non-linear path)
        self.user_embedding_mlp = nn.Embedding(num_users, self.mlp_dim)
        self.item_embedding_mlp = nn.Embedding(num_items, self.mlp_dim)

        # MLP stack
        mlp_input_dim = self.mlp_dim * 2
        mlp_layers_list = []
        for layer_size in mlp_layers:
            mlp_layers_list.append(nn.Linear(mlp_input_dim, layer_size))
            mlp_layers_list.append(nn.ReLU())
            mlp_input_dim = layer_size
        self.mlp_layers = nn.Sequential(*mlp_layers_list)

        # Final prediction layer
        self.output_layer = nn.Linear(gmf_dim + mlp_layers[-1], 1)

        # Sigmoid activation for binary classification
        self.sigmoid = nn.Sigmoid()

        self._init_weights()

    def _init_weights(self):
        # Initialize embeddings and linear layers
        nn.init.normal_(self.user_embedding_gmf.weight, std=0.01)
        nn.init.normal_(self.item_embedding_gmf.weight, std=0.01)
        nn.init.normal_(self.user_embedding_mlp.weight, std=0.01)
        nn.init.normal_(self.item_embedding_mlp.weight, std=0.01)
        
        for layer in self.mlp_layers:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
        
        nn.init.xavier_uniform_(self.output_layer.weight)

    def forward(self, user_indices, item_indices):
        # GMF path
        user_vec_gmf = self.user_embedding_gmf(user_indices)
        item_vec_gmf = self.item_embedding_gmf(item_indices)
        
        gmf_output = user_vec_gmf * item_vec_gmf  # element-wise product

        # MLP path
        user_vec_mlp = self.user_embedding_mlp(user_indices)
        item_vec_mlp = self.item_embedding_mlp(item_indices)
        mlp_input = torch.cat([user_vec_mlp, item_vec_mlp], dim=-1)
        mlp_output = self.mlp_layers(mlp_input)

        # Concatenate GMF and MLP paths
        combined = torch.cat([gmf_output, mlp_output], dim=-1)

        # Final prediction
        logits = self.output_layer(combined)
        output = self.sigmoid(logits).squeeze()

        return output
