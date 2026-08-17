import pandas as pd
import torch
import torch.nn as nn
from torch import optim

veri = pd.read_excel("fraud_data.xlsx")

x = veri[["amount", "time_of_day", "location_distance", "is_international", "past_fraud_count"]].values
y = veri["target"].values

x_t = torch.tensor(x, dtype=torch.float32)
y_t = torch.tensor(y, dtype=torch.float32).view(-1, 1)

# olceklendirme
x_t[:, 0] /= 5000.0
x_t[:, 2] /= 50.0
x_t[:, 4] /= 5.0

# train/test ayrimi (80/20)
n = len(x_t)
test_sayi = int(n * 0.2)
idx = torch.randperm(n)
test_idx, train_idx = idx[:test_sayi], idx[test_sayi:]

x_train, x_test = x_t[train_idx], x_t[test_idx]
y_train, y_test = y_t[train_idx], y_t[test_idx]


class FraudModel(nn.Module):
    def __init__(self):
        super(FraudModel, self).__init__()
        self.k1 = nn.Linear(5, 16)
        self.k2 = nn.Linear(16, 8)
        self.k3 = nn.Linear(8, 1)

    def forward(self, giris):
        ara = torch.relu(self.k1(giris))
        ara = torch.relu(self.k2(ara))
        cixis = torch.sigmoid(self.k3(ara))
        return cixis


model = FraudModel()
itki_fn = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

EPOX = 300

for ep in range(EPOX):
    tahmin = model(x_train)
    itki = itki_fn(tahmin, y_train)

    optimizer.zero_grad()
    itki.backward()
    optimizer.step()

    if (ep + 1) % 50 == 0:
        print(f"Epoch {ep + 1}/{EPOX}, Loss = {itki.item():.4f}")

with torch.no_grad():
    p_test = model(x_test)
    sonuc = (p_test >= 0.5).float()
    dogru = (sonuc == y_test).float().sum()
    acc = (dogru / len(y_test)) * 100
    print(f"Test Accuracy = {acc:.2f}%")

    p_train = model(x_train)
    sonuc_tr = (p_train >= 0.5).float()
    dogru_tr = (sonuc_tr == y_train).float().sum()
    acc_tr = (dogru_tr / len(y_train)) * 100
    print(f"Train Accuracy = {acc_tr:.2f}%")

print("\nYeni tranzaksiyalar ucun risk:")

yeni = torch.tensor([
    [4200.0, 3.0, 45.0, 1.0, 4.0],
    [1500.0, 1.0, 12.0, 0.0, 1.0],
    [3800.0, 2.0, 30.0, 1.0, 2.0],
], dtype=torch.float32)

yeni[:, 0] /= 5000.0
yeni[:, 2] /= 50.0
yeni[:, 4] /= 5.0

adlar = ["A", "B", "C"]

with torch.no_grad():
    p_yeni = model(yeni)
    for i in range(len(yeni)):
        risk_pct = p_yeni[i].item() * 100
        print(f"Tranzaksiya {adlar[i]}: Risk = %{risk_pct:.1f} ({'SURPHELI' if risk_pct >= 50 else 'NORMAL'})")