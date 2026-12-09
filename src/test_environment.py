import numpy as np
import pandas as pd
import sklearn

print("Ambiente configurado!")

print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("Scikit-learn:", sklearn.__version__)

dados = pd.DataFrame({
    "temperatura": [20, 25, 30],
    "umidade": [70, 60, 50],
    "alugueis": [100, 150, 200]
})

print("\nDados de teste:")
print(dados)