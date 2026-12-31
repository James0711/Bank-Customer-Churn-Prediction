import pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, pathlib
root=pathlib.Path.home()/"workspace/your_files/bank-customer-churn-prediction"
df=pd.read_csv(root/"data/Churn_Modelling.csv")
NAVY='#12355B'; TEAL='#1B998B'; ORANGE='#E4572E'
df['AgeBand']=pd.cut(df.Age,[0,29,39,49,59,200],labels=['<30','30-39','40-49','50-59','60+'])
active=df.groupby('IsActiveMember').Exited.mean()*100; active.index=['Inactive','Active']
fig,axes=plt.subplots(2,3,figsize=(15,8)); fig.suptitle('Bank Customer Churn — EDA Dashboard',fontsize=17,fontweight='bold')
panels=[(df.groupby('Geography').Exited.mean()*100,'Geography'),(active,'Activity'),(df.groupby('NumOfProducts').Exited.mean()*100,'Products'),(df.groupby('AgeBand',observed=True).Exited.mean()*100,'Age band'),(df.groupby('Gender').Exited.mean()*100,'Gender')]
for ax,(s,t) in zip(axes.flat,panels):
    ax.bar([str(x) for x in s.index],s.values,color=NAVY); ax.set_title(t); ax.set_ylabel('Churn %'); ax.axhline(20.37,color=ORANGE,linestyle='--')
    for i,v in enumerate(s.values): ax.text(i,v+1,f'{v:.1f}%',ha='center',fontsize=9)
ax=axes.flat[5]; ax.hist(df[df.Exited==0].Age,bins=20,alpha=.7,label='Stayed',color=TEAL); ax.hist(df[df.Exited==1].Age,bins=20,alpha=.7,label='Left',color=ORANGE); ax.set_title('Age: stayed vs left'); ax.legend(frameon=False)
fig.tight_layout(rect=[0,0,1,.94])
fig.savefig(root/'reports/eda_dashboard.png',dpi=200)
fig.savefig(root/'reports/day2_eda_dashboard.png',dpi=200)
print('done')
