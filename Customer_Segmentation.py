import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

data = pd.read_csv("OnlineRetail.csv" , encoding= "ISO-8859-1")
print(data.head(5))
print(data.info())
data = data.dropna(subset= ["CustomerID"])
data = data[(data["Quantity"]>0) & (data["UnitPrice"]>0)]
data["TotalPrice"] = data["Quantity"] * data["UnitPrice"]
data["InvoiceDate"] = pd.to_datetime(data["InvoiceDate"])
snapshot_date = data["InvoiceDate"].max() + pd.Timedelta(days= 1)
rfm = data.groupby("CustomerID").agg({
    "InvoiceDate" : lambda x: (snapshot_date - x.max()).days,
    "InvoiceNo" : "count",
    "TotalPrice" : "sum"
})                            
rfm.columns = ["Recency","Frequency","Monetary"]
rfm.reset_index(inplace = True)
scaler = StandardScaler()
rfm_scaled = scaler.fit_transform(rfm[["Recency","Frequency","Monetary"]])
inertia = []
for k in range(1,11):
    km = KMeans(n_clusters= k , random_state= 42)
    km.fit(rfm_scaled)
    inertia.append(km.inertia_)

plt.figure(figsize=(8,5))
plt.plot(range(1,11),inertia , marker = "o")
plt.xlabel("No of Clusters")
plt.ylabel("Inertia")
plt.title("Elbow Method")
plt.show()

