import pandas as pd

df = pd.read_csv('train.csv.gz', compression='gzip', nrows=1000000)
df.to_csv('avazu_sample.csv', index=False)
print("Created data/avazu_sample.csv with shape:", df.shape)
