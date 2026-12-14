import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
os.chdir(os.path.dirname(os.path.abspath(__file__))); os.makedirs("cards", exist_ok=True)
NAVY="#111b2e"; BG="#f7f8fc"; INK="#1c2942"; GREY="#5b6b87"; OR="#e2552f"; BL="#2c6fbb"
SRC="Data: UCI Wine data set (Aeberhard and Forina, 1991), 178 wines, 13 measurements"
def T(f,x,y,s,size,c=INK,w="normal",ha="left"):
    f.text(x/1080,1-y/1080,s,fontsize=size*0.98,color=c,fontweight=w,ha=ha,va="center",linespacing=1.55)
def card(n,title,sub):
    f=plt.figure(figsize=(10.8,10.8),dpi=100,facecolor=BG)
    f.add_artist(Rectangle((0,1-38/1080),1,38/1080,color=NAVY,transform=f.transFigure))
    T(f,65,110,title,29,NAVY,"bold"); T(f,65,200,sub,17.5,GREY)
    T(f,65,1032,SRC,12,GREY); T(f,1015,1032,f"{n}/4",12.5,GREY,ha="right")
    return f
def save(f,name):
    f.savefig("cards/"+name+".png",dpi=100,facecolor=BG); plt.close(f)
    Image.open("cards/"+name+".png").convert("RGB").save("cards/"+name+".jpg",quality=95)
def axes(f,r):
    a=f.add_axes(r,facecolor=BG); a.spines[["top","right"]].set_visible(False); a.tick_params(labelsize=13); return a
cols=["alcohol","malic_acid","ash","alcalinity_of_ash","magnesium","total_phenols","flavanoids","nonflavanoid_phenols","proanthocyanins","color_intensity","hue","od280_od315","proline"]
df=pd.read_csv("data/wine.data",header=None,names=["cultivar"]+cols)
E=pd.read_csv("results_eigenvalues.csv",index_col=0); A=pd.read_csv("results_cv_accuracy.csv")
lam=E.eigenvalue.to_numpy(); q95=E["shuffled 95th pct"].to_numpy()

f=card(1,"How many dimensions does\nwine chemistry need?","13 lab measurements per wine. How many independent directions do they carry?")
for x,big,small in [(65,"178","wines from three\ncultivars, one region"),(385,"13","chemical measurements\nper wine"),(735,"14 of 78","pairs of measurements\nwith |r| above 0.5")]:
    T(f,x,330,big,34,OR,"bold"); T(f,x,415,small,16,INK)
R=np.corrcoef(df[cols].to_numpy(float),rowvar=False)
a=f.add_axes([0.32,0.14,0.36,0.36]); a.imshow(R,cmap="RdBu_r",vmin=-1,vmax=1); a.set_xticks([]); a.set_yticks([])
a.set_title("correlation matrix (red +, blue -)",fontsize=13,color=GREY)
T(f,65,975,"Strongest pair: total phenols and flavanoids, r = 0.865.",17)
save(f,"card1_question")

f=card(2,"Method and equations","Principal component analysis on standardised data, three ways to pick k.")
def H(y_,s_): T(f,65,y_,s_,19.5,OR,"bold")
H(255,"Standardise, then eigendecompose the correlation matrix")
T(f,65,325,r"$z_{ij}=\frac{x_{ij}-\bar x_j}{s_j},\qquad R=\frac{1}{n-1}Z^{\top}Z=V\Lambda V^{\top},\qquad \sum_j\lambda_j=13$",22)
H(410,"Share of variance and component scores")
T(f,65,475,r"$\mathrm{share}_j=\lambda_j/13,\qquad t_j=Z\,v_j$",23)
H(555,"Three rules for k")
T(f,65,660,"Kaiser: keep "+r"$\lambda_j>1$"+".   80% rule: smallest k with "+r"$\sum_{j\leq k}\lambda_j/13\geq0.8$"+".\nParallel analysis: keep "+r"$\lambda_j$"+" if it beats the 95th percentile\nof eigenvalues from 1,000 column-shuffled copies of the data.",18)
H(790,"Stability")
T(f,65,845,"1,000 bootstrap resamples, agreement "+r"$|\cos\theta_j|=|v_j^{\top}v_j^{(b)}|$",19)
T(f,65,935,"Then a logistic regression on the first k components, 10 x 10-fold\ncross-validation, to see how many the cultivars need.",17)
save(f,"card2_equations")

f=card(3,"Three components are signal.\nThe rest look like noise.","Observed eigenvalues against the same data with each column shuffled.")
j=np.arange(1,14); a=axes(f,[0.1,0.2,0.84,0.55])
a.plot(j,lam,"o-",color=NAVY,lw=3,ms=9,label="observed eigenvalue")
a.plot(j,q95,"s--",color=OR,lw=2.5,ms=7,label="95th pct, shuffled data")
a.axhline(1,color=GREY,lw=1,ls=":",label="Kaiser line")
a.set_xticks(j); a.set_xlabel("component",fontsize=14); a.set_ylabel("eigenvalue",fontsize=14); a.legend(frameon=False,fontsize=14)
for k in range(4): a.annotate(f"{lam[k]:.2f}",(k+1,lam[k]),xytext=(10,6),textcoords="offset points",fontsize=13,color=NAVY)
T(f,65,975,"PC3: 1.446 vs threshold 1.325. PC4: 0.919 vs 1.240.",17)
save(f,"card3_chart")

f=card(4,"Results","Three stable components, and two are enough to separate the cultivars.")
acc=dict(zip(A.k,A["cv accuracy"]))
rows=[("Components kept: Kaiser / parallel / 80% rule","3 / 3 / 5"),("Variance in PC1, PC2, PC3","36.2%, 19.2%, 11.1%"),("Bootstrap median |cos|, PC1 to PC3","0.995, 0.986, 0.966"),("Bootstrap median |cos|, PC4 and PC5","0.809, 0.712"),("CV accuracy, 1 / 2 / 13 components",f"{acc[1]:.1%} / {acc[2]:.1%} / {acc[13]:.1%}"),("2 components, no standardising","68.7%")]
for i,(lab,v) in enumerate(rows):
    y_=275+55*i; T(f,65,y_,lab,18.5); T(f,1015,y_,v,19.5,NAVY,"bold","right")
T(f,65,640,"PC1 is a phenol axis (flavanoids 0.92), PC2 is colour and\nalcohol (0.84, 0.76). Unscaled, proline takes 99.8% of the\nvariance, which is why standardising comes first.",17.5,OR,"bold")
T(f,65,800,"Limits: 178 wines, three cultivars, one region. Accuracy gaps of\n1 to 2 points are within fold noise (sd 3 to 5 points).",16,GREY)
T(f,65,920,"github.com/Dionlucil/wine-pca-dimensions",24,NAVY,"bold")
save(f,"card4_results")
print("ok")
