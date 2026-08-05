import os
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Utilizando dispositivo: {device}")

epocas = 1000

n_amostras = 500

tempo_contrato = np.random.randint(1, 48, n_amostras)        # 1 a 48 meses
faturamento = np.random.uniform(29.90, 299.90, n_amostras)   # valor mensal
chamados_suporte = np.random.randint(0, 10, n_amostras)      # quantidade
dias_inativo = np.random.randint(0, 30, n_amostras)          # dias

score_churn = (chamados_suporte * 0.4) + (dias_inativo * 0.3) - (tempo_contrato * 0.1) + np.random.normal(0, 1, n_amostras)
churn = (score_churn > 2.0).astype(int)

df_saas = pd.DataFrame({
    'Tempo_Contrato': tempo_contrato,
    'Faturamento': faturamento,
    'Chamados_Suporte': chamados_suporte,
    'Dias_Inativo': dias_inativo,
    'Churn': churn
})

print("Primeiras linhas do dataset de Churn SaaS:")
print(df_saas.head())

X_raw = df_saas[['Tempo_Contrato', 'Faturamento', 'Chamados_Suporte', 'Dias_Inativo']].values
X_norm = (X_raw - X_raw.mean(axis=0)) / X_raw.std(axis=0)

x_tensor = torch.tensor(X_norm, dtype=torch.float32)
y_tensor = torch.tensor(df_saas['Churn'].values, dtype=torch.float32).unsqueeze(1)

print(f"shape 1 {x_tensor.shape}")
print(f"shape 2 {y_tensor.shape}")

class MLPChurn(nn.Module):
    def __init__(self):
        super(MLPChurn, self).__init__()

        self.fc1 = nn.Linear(in_features=4, out_features=8)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(in_features=8, out_features=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        fc1 = self.relu(self.fc1(x))
        fc2 = self.sigmoid(self.fc2(fc1))
        return fc2

modelo = MLPChurn().to(device)
criterio = nn.BCELoss()
optm = optim.Adam(modelo.parameters(), lr=0.05)
loss_history = []

for epoca in range(epocas):
    modelo.train()
    optm.zero_grad()
    predict = modelo(x_tensor)
    loss = criterio(predict, y_tensor)
    loss_history.append(loss.item())
    loss.backward()
    optm.step()

    if (epoca + 1) % 200 == 0:
            print(f"Época {epoca+1:04d}/{epocas} -- Loss : {loss.item():.4f}")

print(loss_history)