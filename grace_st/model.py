import torch
import torch.nn as nn
import torch.nn.functional as F

class GraphAttentionLayer(nn.Module):
    def __init__(self, in_features, out_features, dropout=0):
        super(GraphAttentionLayer, self).__init__()
        self.dropout = nn.Dropout(dropout)

        self.W = nn.Parameter(torch.zeros(size=(in_features, out_features)))
        nn.init.xavier_uniform_(self.W.data, gain=1.414)

        self.a_left = nn.Parameter(torch.zeros(size=(out_features, 1)))
        self.a_right = nn.Parameter(torch.zeros(size=(out_features, 1)))
        nn.init.xavier_uniform_(self.a_left.data, gain=1.414)
        nn.init.xavier_uniform_(self.a_right.data, gain=1.414)

    def forward(self, x, adj):
        h = torch.mm(x, self.W)
        N = h.size()[0]
        
        a_input_left = torch.matmul(h, self.a_left).squeeze(1)
        a_input_right = torch.matmul(h, self.a_right).squeeze(1)
        e = F.leaky_relu(a_input_left.unsqueeze(1) + a_input_right.unsqueeze(0), negative_slope=0.2)

        zero_vec = -9e15 * torch.ones_like(e)
        attention = torch.where(adj > 0, e, zero_vec)
        attention = F.softmax(attention, dim=1)
        attention = self.dropout(attention)

        h_prime = torch.matmul(attention, h)
        return F.elu(h_prime)

class Encoder(nn.Module):
    def __init__(self, nfeat, nhid_layers):
        super(Encoder, self).__init__()
        self.layers = nn.ModuleList([
            GraphAttentionLayer(nfeat if i == 0 else nhid_layers[i], nhid_layers[i + 1])
            for i in range(len(nhid_layers) - 1)
        ])
        self.output_layer = nn.Linear(nhid_layers[-1], nhid_layers[-1])

    def forward(self, x, adj):
        for attn_layer in self.layers:
            x = attn_layer(x, adj)
        return F.elu(self.output_layer(x))

class Decoder(nn.Module):
    def __init__(self, nfeat, nhid_layers):
        super(Decoder, self).__init__()
        self.layers = nn.ModuleList([
            GraphAttentionLayer(nhid_layers[i], nhid_layers[i - 1])
            for i in range(len(nhid_layers) - 1, 0, -1)
        ])
        self.output_layer_x = nn.Linear(nhid_layers[0], nfeat)
        self.output_layer_adj = nn.Linear(nhid_layers[0], nhid_layers[0])

    def forward(self, x, adj):
        for attn_layer in self.layers:
            x = attn_layer(x, adj)

        recon_x = F.elu(self.output_layer_x(x))
        z = F.relu(self.output_layer_adj(x))
        recon_adj = torch.sigmoid(torch.matmul(z, z.t()))

        return recon_x, recon_adj

class GRACE(nn.Module):
    def __init__(self, input_dim, hidden_dims):
        super(GRACE, self).__init__()
        self.encoder = Encoder(input_dim, hidden_dims)
        self.decoder = Decoder(input_dim, hidden_dims)

    def forward(self, x, combined_adj):
        h = self.encoder(x, combined_adj)
        recon_x, recon_adj_logits = self.decoder(h, combined_adj)
        return recon_x, recon_adj_logits, h

class SpatialGradientNetwork(nn.Module):
    def __init__(self, n_genes, hidden_dims_spatial, hidden_dims_exp, activation_fn=nn.ReLU()):
        super(SpatialGradientNetwork, self).__init__()

        if isinstance(hidden_dims_spatial, int):
            hidden_dims_spatial = [hidden_dims_spatial]
        if isinstance(hidden_dims_exp, int):
            hidden_dims_exp = [hidden_dims_exp]
            
        s_layers = []
        input_dim = 2
        for h_dim in hidden_dims_spatial:
            s_layers.extend([nn.Linear(input_dim, h_dim), activation_fn])
            input_dim = h_dim
        s_layers.append(nn.Linear(input_dim, 1))
        self.spatial_net = nn.Sequential(*s_layers)

        a_layers = []
        input_dim = 1
        for h_dim in hidden_dims_exp:
            a_layers.extend([nn.Linear(input_dim, h_dim), activation_fn])
            input_dim = h_dim
        a_layers.append(nn.Linear(input_dim, n_genes))
        self.expression_net = nn.Sequential(*a_layers)

    def forward(self, x_spatial):
        exp_gradient = self.spatial_net(x_spatial)
        recon_expr = self.expression_net(exp_gradient)
        return exp_gradient, recon_expr

