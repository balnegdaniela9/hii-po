
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

st.set_page_config(page_title="Malnutrition Analytics Dashboard",page_icon="🩺",layout="wide")
st.markdown("""
<style>
.stApp{background:#f1f3ff}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#172d4c,#123b67)}
[data-testid="stSidebar"] *{color:white}
.block-container{padding-top:1rem}
.metric-card{background:white;border-radius:14px;padding:15px;min-height:100px;box-shadow:0 2px 10px #cbd4e5;border-top:4px solid #438bd7}
.metric-label{font-size:12px;color:#60718b;font-weight:700}
.metric-value{font-size:27px;color:#172b50;font-weight:800}
.panel{background:white;border-radius:14px;padding:14px;box-shadow:0 2px 10px #cbd4e5;margin-bottom:12px}
</style>""",unsafe_allow_html=True)

REQ=["Child_ID","Barangay","Age_Months","Sex","Birth_Weight_kg","Immunization_Status","Monthly_Household_Income_PHP","Household_Size","Exclusive_Breastfeeding","Nutritional_Status","Data_Year"]
ORDER=["Normal","Moderate","Severe"]
COLORS={"Normal":"#39aa75","Moderate":"#f2a83b","Severe":"#df5555"}

st.sidebar.markdown("## 🩺 MALNUTRITION\n### ANALYTICS DASHBOARD\nVeruela, Agusan del Sur")
page=st.sidebar.radio("NAVIGATION",["Overview","Risk Profiling","Barangay Comparison","Model Performance","About"])
up=st.sidebar.file_uploader("Upload updated CSV",type="csv")
try: df=pd.read_csv(up) if up else pd.read_csv("malnutrition_children.csv")
except Exception as e: st.error(f"Cannot load CSV: {e}"); st.stop()
missing=[c for c in REQ if c not in df.columns]
if missing: st.error("Missing columns: "+", ".join(missing)); st.stop()
for c in ["Age_Months","Birth_Weight_kg","Monthly_Household_Income_PHP","Household_Size","Data_Year"]:
    df[c]=pd.to_numeric(df[c],errors="coerce")
df=df.dropna(subset=["Child_ID","Barangay","Nutritional_Status"])
df["Nutritional_Status"]=df["Nutritional_Status"].astype(str).str.title()
df=df[df.Nutritional_Status.isin(ORDER)]

st.sidebar.markdown("### FILTERS")
b=st.sidebar.selectbox("Barangay",["All Barangays"]+sorted(df.Barangay.unique()))
ag=st.sidebar.selectbox("Age Group",["All Ages","0–5 months","6–23 months","24–59 months"])
sx=st.sidebar.selectbox("Sex",["All","Male","Female"])
ns=st.sidebar.selectbox("Nutritional Status",["All"]+ORDER)
yr=st.sidebar.slider("Data Years",int(df.Data_Year.min()),int(df.Data_Year.max()),(int(df.Data_Year.min()),int(df.Data_Year.max())))
if st.sidebar.button("↻ Reset Filters"): st.rerun()
f=df.copy()
if b!="All Barangays": f=f[f.Barangay==b]
if ag=="0–5 months": f=f[f.Age_Months.between(0,5)]
elif ag=="6–23 months": f=f[f.Age_Months.between(6,23)]
elif ag=="24–59 months": f=f[f.Age_Months.between(24,59)]
if sx!="All": f=f[f.Sex==sx]
if ns!="All": f=f[f.Nutritional_Status==ns]
f=f[f.Data_Year.between(*yr)]

st.markdown("# 🩺 Risk Profiling of Malnutrition")
st.markdown("**Among Children Aged 0–59 Months in Selected Barangays of Veruela, Agusan del Sur**")
st.caption("Interactive prototype · Filter the records using the sidebar.")

def train_model():
    feats=["Age_Months","Birth_Weight_kg","Monthly_Household_Income_PHP","Household_Size","Sex","Immunization_Status","Exclusive_Breastfeeding","Barangay"]
    d=df.dropna(subset=feats+["Nutritional_Status"])
    X=pd.get_dummies(d[feats],columns=["Sex","Immunization_Status","Exclusive_Breastfeeding","Barangay"])
    y=(d.Nutritional_Status!="Normal").astype(int)
    if len(y)<20 or y.nunique()<2: return None
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,random_state=42,stratify=y)
    model=RandomForestClassifier(n_estimators=160,random_state=42,class_weight="balanced")
    model.fit(Xtr,ytr); pred=model.predict(Xte)
    return model,X,Xte,yte,pred,Xtr

if page=="Overview":
    cnt=f.Nutritional_Status.value_counts()
    total=len(f); normal=int(cnt.get("Normal",0)); mod=int(cnt.get("Moderate",0)); sev=int(cnt.get("Severe",0))
    model_info=train_model(); acc=accuracy_score(model_info[3],model_info[4])*100 if model_info else 0
    cards=st.columns(4)
    vals=[("👧 TOTAL CHILDREN",f"{total:,}","#398bd5"),("🥧 AT RISK",f"{(mod+sev)/total*100:.1f}%" if total else "0%","#e98578"),("📈 NORMAL NUTRITION",f"{normal/total*100:.1f}%" if total else "0%","#38aa8a"),("🛡️ MODEL ACCURACY",f"{acc:.1f}%","#8b7bd6")]
    for c,(label,val,color) in zip(cards,vals):
        c.markdown(f'<div class="metric-card" style="border-top-color:{color}"><div class="metric-label">{label}</div><div class="metric-value">{val}</div></div>',unsafe_allow_html=True)
    st.write("")
    a,b,c=st.columns([1,1.7,1])
    with a:
        st.markdown('<div class="panel">',unsafe_allow_html=True); st.subheader("🥗 Nutritional Status Distribution")
        p=pd.DataFrame({"Status":ORDER,"Children":[int(cnt.get(x,0)) for x in ORDER]})
        fig=px.pie(p,names="Status",values="Children",hole=.48,color="Status",color_discrete_map=COLORS)
        fig.update_traces(textinfo="percent+value",textposition="inside"); fig.update_layout(height=300,margin=dict(t=5,b=5))
        st.plotly_chart(fig,use_container_width=True); st.markdown("</div>",unsafe_allow_html=True)
    with b:
        st.markdown('<div class="panel">',unsafe_allow_html=True); st.subheader("📊 Barangay Comparison")
        g=f.groupby(["Barangay","Nutritional_Status"]).size().reset_index(name="Children")
        if len(g):
            g["Percent"]=g["Children"]/g.groupby("Barangay")["Children"].transform("sum")*100
            fig=px.bar(g,x="Barangay",y="Percent",color="Nutritional_Status",barmode="group",color_discrete_map=COLORS)
            fig.update_layout(height=300,margin=dict(t=5,b=5)); st.plotly_chart(fig,use_container_width=True)
        st.markdown("</div>",unsafe_allow_html=True)
    with c:
        st.markdown('<div class="panel">',unsafe_allow_html=True); st.subheader("🔎 Risk Profiling")
        if model_info:
            m,X,*_=model_info
            imp=pd.DataFrame({"Factor":X.columns,"Importance":m.feature_importances_}).sort_values("Importance").tail(5)
            fig=px.bar(imp,x="Importance",y="Factor",orientation="h",color="Importance",color_continuous_scale="Blues")
            fig.update_layout(height=300,margin=dict(t=5,b=5)); st.plotly_chart(fig,use_container_width=True)
        st.markdown("</div>",unsafe_allow_html=True)
    a,b,c=st.columns([1,1,1])
    with a:
        st.markdown('<div class="panel">### ⚙️ Model Performance\nSee the Model Performance page for evaluation metrics and confusion matrix.</div>',unsafe_allow_html=True)
    with b:
        st.markdown('<div class="panel">### 💡 Key Insights',unsafe_allow_html=True)
        st.write(f"• {normal/total*100:.1f}% normal nutrition." if total else "No matching records.")
        st.write(f"• {(mod+sev)/total*100:.1f}% moderate or severe." if total else "")
        st.markdown("</div>",unsafe_allow_html=True)
    with c:
        st.markdown('<div class="panel">### 🎯 Decision Support',unsafe_allow_html=True)
        st.write("• Review children at risk.\n\n• Prioritize nutrition follow-up.\n\n• Coordinate with health personnel.")
        st.markdown("</div>",unsafe_allow_html=True)
    st.subheader("📋 Filtered Child Records"); st.dataframe(f,use_container_width=True,hide_index=True)
    st.download_button("⬇️ Download filtered records",f.to_csv(index=False).encode(), "filtered_malnutrition_records.csv","text/csv")

elif page=="Risk Profiling":
    st.subheader("🔎 Risk Profiling")
    risk=f[f.Nutritional_Status.isin(["Moderate","Severe"])]
    x,y=st.columns(2); x.metric("Children at risk",len(risk)); y.metric("At-risk share",f"{len(risk)/len(f)*100:.1f}%" if len(f) else "0%")
    st.dataframe(risk,use_container_width=True,hide_index=True)
    st.download_button("Download at-risk records",risk.to_csv(index=False).encode(),"children_at_risk.csv","text/csv")

elif page=="Barangay Comparison":
    st.subheader("📍 Barangay Comparison")
    g=f.groupby(["Barangay","Nutritional_Status"]).size().reset_index(name="Children")
    fig=px.bar(g,x="Barangay",y="Children",color="Nutritional_Status",barmode="group",color_discrete_map=COLORS)
    st.plotly_chart(fig,use_container_width=True)
    st.dataframe(g,use_container_width=True,hide_index=True)

elif page=="Model Performance":
    st.subheader("🤖 Random Forest Model Performance")
    st.warning("The included CSV is synthetic demonstration data. Do not report these metrics as actual public-health findings.")
    info=train_model()
    if info:
        model,X,Xte,yte,pred,Xtr=info
        metrics=[accuracy_score(yte,pred),precision_score(yte,pred,zero_division=0),recall_score(yte,pred,zero_division=0),f1_score(yte,pred,zero_division=0)]
        cols=st.columns(4)
        for col,label,val in zip(cols,["Accuracy","Precision","Recall","F1-score"],metrics): col.metric(label,f"{val*100:.1f}%")
        a,b=st.columns(2)
        with a:
            st.markdown("#### Confusion Matrix")
            cm=confusion_matrix(yte,pred,labels=[0,1])
            fig=px.imshow(cm,x=["Normal","At Risk"],y=["Normal","At Risk"],text_auto=True,color_continuous_scale="Blues")
            st.plotly_chart(fig,use_container_width=True)
        with b:
            st.markdown("#### Feature Importance")
            imp=pd.DataFrame({"Feature":X.columns,"Importance":model.feature_importances_}).sort_values("Importance").tail(10)
            fig=px.bar(imp,x="Importance",y="Feature",orientation="h",color="Importance",color_continuous_scale="Teal")
            st.plotly_chart(fig,use_container_width=True)
        st.caption(f"Stratified 75/25 split: {len(Xtr)} training records, {len(Xte)} test records.")
    else: st.info("Not enough records to train the model.")

elif page=="About":
    st.subheader("ℹ️ About")
    st.write("Dashboard prototype for exploring nutritional status, child risk profiles, barangay comparisons, and Random Forest model evaluation for children aged 0–59 months.")
    st.info("malnutrition_children.csv contains synthetic sample records for testing only. Replace with approved, anonymized health records before research use.")
    st.write("Required CSV columns:",", ".join(REQ))
st.sidebar.markdown("---")
st.sidebar.caption("Healthy Children, A Healthier Veruela")
