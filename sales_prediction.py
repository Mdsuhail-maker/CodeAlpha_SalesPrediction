from pathlib import Path
import pandas as pd, matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
B=Path(__file__).parent; O=B/"outputs"; O.mkdir(exist_ok=True)
df=pd.read_csv(B/"sales_demo.csv"); nums=["tv_ad_spend","radio_ad_spend","newspaper_ad_spend"]; cats=["target_segment","platform"]
prep=ColumnTransformer([("num",Pipeline([("imp",SimpleImputer(strategy="median")),("scale",StandardScaler())]),nums),
("cat",Pipeline([("imp",SimpleImputer(strategy="most_frequent")),("oh",OneHotEncoder(handle_unknown="ignore"))]),cats)])
model=Pipeline([("prep",prep),("reg",LinearRegression())]); X=df[nums+cats]; y=df.sales
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42); model.fit(Xtr,ytr); p=model.predict(Xte)
report=f"MAE: {mean_absolute_error(yte,p):.3f}\nRMSE: {mean_squared_error(yte,p)**.5:.3f}\nR2: {r2_score(yte,p):.4f}\n"
print(report); (O/"metrics.txt").write_text(report,encoding="utf-8")
plt.figure(figsize=(7,6)); plt.scatter(yte,p,alpha=.7); lo=min(yte.min(),p.min()); hi=max(yte.max(),p.max()); plt.plot([lo,hi],[lo,hi],"r--")
plt.xlabel("Actual sales"); plt.ylabel("Predicted sales"); plt.title("Sales — Actual vs Predicted"); plt.tight_layout(); plt.savefig(O/"actual_vs_predicted.png",dpi=160); plt.close()
