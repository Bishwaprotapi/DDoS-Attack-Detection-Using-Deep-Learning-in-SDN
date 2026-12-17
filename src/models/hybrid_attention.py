"""HybridAttentionNet -- project-defined hybrid (no publication with this name was found, see
research/model_provenance.md). Family: MLP + 1D-CNN + BiLSTM + attention + adaptive fusion
(cf. CNN-BiLSTM-attention IDS literature). NOTE: the CNN/BiLSTM axis is the *feature axis*
(ordered flow-statistic groups), not time; InSDN CSV rows are independent flows."""
import torch, torch.nn as nn, torch.nn.functional as F


class HybridAttentionNet(nn.Module):
    def __init__(self, n_features, n_classes, d=64, cnn_ch=32, lstm_h=32, dropout=0.2,
                 use_mlp=True, use_cnn=True, use_bilstm=True, use_attention=True, adaptive_fusion=True):
        super().__init__()
        self.flags = dict(use_mlp=use_mlp, use_cnn=use_cnn, use_bilstm=use_bilstm,
                          use_attention=use_attention, adaptive_fusion=adaptive_fusion)
        self.d = d
        self.branches = nn.ModuleDict()
        if use_mlp:
            self.branches["mlp"] = nn.Sequential(nn.Linear(n_features, 128), nn.BatchNorm1d(128), nn.GELU(),
                                                 nn.Dropout(dropout), nn.Linear(128, d), nn.GELU())
        if use_cnn:
            self.cnn = nn.Sequential(nn.Conv1d(1, cnn_ch, 3, padding=1), nn.BatchNorm1d(cnn_ch), nn.GELU(),
                                     nn.Conv1d(cnn_ch, 2 * cnn_ch, 3, padding=1), nn.BatchNorm1d(2 * cnn_ch), nn.GELU())
            self.branches["cnn"] = nn.Sequential(nn.Linear(4 * cnn_ch, d), nn.GELU())  # avg||max pooled
        if use_bilstm:
            self.lstm = nn.LSTM(1, lstm_h, batch_first=True, bidirectional=True)
            if use_attention:
                self.att = nn.Sequential(nn.Linear(2 * lstm_h, lstm_h), nn.Tanh(), nn.Linear(lstm_h, 1))
            self.branches["bilstm"] = nn.Sequential(nn.Linear(2 * lstm_h, d), nn.GELU())
        nb = len(self.branches)
        assert nb > 0
        self.gate = nn.Linear(nb * d, nb) if adaptive_fusion and nb > 1 else None
        fused = d if (self.gate is not None or nb == 1) else nb * d
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(fused, d), nn.GELU(), nn.Linear(d, n_classes))
        self.last_att = None
        self.last_gate = None

    def forward(self, x):
        outs = []
        for name in self.branches:
            if name == "mlp":
                h = self.branches["mlp"](x)
            elif name == "cnn":
                z = self.cnn(x.unsqueeze(1))
                h = self.branches["cnn"](torch.cat([z.mean(-1), z.amax(-1)], 1))
            else:
                o, _ = self.lstm(x.unsqueeze(-1))                      # [B,F,2H]
                if self.flags["use_attention"]:
                    a = torch.softmax(self.att(o).squeeze(-1), 1)      # [B,F]
                    self.last_att = a.detach()
                    pooled = (a.unsqueeze(-1) * o).sum(1)
                else:
                    pooled = o.mean(1)
                h = self.branches["bilstm"](pooled)
            outs.append(h)
        if len(outs) == 1:
            f = outs[0]
        elif self.gate is not None:
            g = torch.softmax(self.gate(torch.cat(outs, 1)), 1)        # [B,nb] adaptive weights
            self.last_gate = g.detach()
            f = (g.unsqueeze(-1) * torch.stack(outs, 1)).sum(1)
        else:
            f = torch.cat(outs, 1)
        return self.head(f)
