import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
import timm
import numpy as np
import cv2
import matplotlib.cm as mpl_cm
from PIL import Image
import pandas as pd
import io
import os
import google.generativeai as genai
from docx import Document
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(
    page_title='Crop Disease Detection System',
    page_icon='🌿',
    layout='wide',
    initial_sidebar_state='expanded'
)

st.markdown("""
<style>
.main-title {
    font-size: 2.2rem; font-weight: 800;
    color: #1B5E20; text-align: center; margin-bottom: 0.2rem;
}
.sub-title {
    font-size: 1rem; color: #555;
    text-align: center; margin-bottom: 1.5rem;
}
.metric-box {
    background: #E8F5E9; border-radius: 10px;
    padding: 14px 18px; margin: 6px 0;
    border-left: 4px solid #2E7D32;
}
.metric-label { font-size: 0.8rem; color: #555; font-weight: 600; }
.metric-value { font-size: 1.4rem; color: #1B5E20; font-weight: 800; }
.model-header { font-size:1rem; font-weight:700; color:#1B5E20; margin-bottom:6px; }
.treatment-box {
    background:#F3E5F5; border-radius:10px;
    padding:16px; border-left:4px solid #6A1B9A;
    margin-top:10px;
}
</style>
""", unsafe_allow_html=True)

MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

CLASS_NAMES = [
    'Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust',
    'Apple___healthy', 'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot',
    'Corn_(maize)___Common_rust_', 'Corn_(maize)___Northern_Leaf_Blight',
    'Corn_(maize)___healthy', 'Pepper,_bell___Bacterial_spot',
    'Pepper,_bell___healthy', 'Potato___Early_blight', 'Potato___Late_blight',
    'Potato___healthy', 'Tomato___Bacterial_spot', 'Tomato___Early_blight',
    'Tomato___Late_blight', 'Tomato___Leaf_Mold', 'Tomato___Septoria_leaf_spot',
    'Tomato___Spider_mites Two-spotted_spider_mite', 'Tomato___Target_Spot',
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus', 'Tomato___Tomato_mosaic_virus',
    'Tomato___healthy'
]
NUM_CLASSES = len(CLASS_NAMES)

TREATMENTS = {
    'Apple___Apple_scab':            {'cause':'Venturia inaequalis fungus',     'urgency':'Moderate','steps':['Apply fungicide (captan or myclobutanil)','Remove and destroy infected leaves','Improve air circulation by pruning','Avoid overhead irrigation'],'prevent':'Plant resistant varieties, apply dormant sprays'},
    'Apple___Black_rot':             {'cause':'Botryosphaeria obtusa fungus',   'urgency':'High',    'steps':['Prune and destroy infected branches','Apply copper-based fungicide','Remove mummified fruits from tree','Sanitize pruning tools between cuts'],'prevent':'Maintain tree vigor, remove dead wood promptly'},
    'Apple___Cedar_apple_rust':      {'cause':'Gymnosporangium juniperi-virginianae','urgency':'Moderate','steps':['Apply fungicide at pink bud stage','Remove nearby juniper/cedar trees if possible','Use myclobutanil or triadimefon sprays'],'prevent':'Plant rust-resistant apple varieties'},
    'Apple___healthy':               {'cause':'No disease detected',            'urgency':'None',    'steps':['Continue regular monitoring','Maintain proper irrigation','Apply preventive fungicide before rainy season'],'prevent':'Regular inspection every 2 weeks'},
    'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot':{'cause':'Cercospora zeae-maydis','urgency':'High','steps':['Apply strobilurin fungicide','Rotate crops — avoid corn after corn','Use resistant hybrid varieties','Improve field drainage'],'prevent':'Crop rotation and resistant varieties'},
    'Corn_(maize)___Common_rust_':   {'cause':'Puccinia sorghi fungus',         'urgency':'Moderate','steps':['Apply fungicide (propiconazole)','Plant resistant hybrids','Scout fields regularly after silking'],'prevent':'Use rust-resistant corn hybrids'},
    'Corn_(maize)___Northern_Leaf_Blight':{'cause':'Exserohilum turcicum',      'urgency':'High',    'steps':['Apply fungicide at early disease onset','Use resistant hybrids','Crop rotation with non-host plants','Bury infected crop residue'],'prevent':'Resistant varieties and crop rotation'},
    'Corn_(maize)___healthy':        {'cause':'No disease detected',            'urgency':'None',    'steps':['Continue monitoring','Maintain proper soil nutrition','Ensure adequate spacing for air flow'],'prevent':'Regular scouting every 7-10 days'},
    'Pepper,_bell___Bacterial_spot': {'cause':'Xanthomonas campestris bacterium','urgency':'High',   'steps':['Apply copper bactericide immediately','Remove severely infected plants','Avoid working in wet fields','Use drip irrigation instead of overhead'],'prevent':'Use certified disease-free seeds'},
    'Pepper,_bell___healthy':        {'cause':'No disease detected',            'urgency':'None',    'steps':['Continue regular monitoring','Maintain proper fertilization','Ensure good drainage'],'prevent':'Inspect weekly during humid weather'},
    'Potato___Early_blight':         {'cause':'Alternaria solani fungus',       'urgency':'Moderate','steps':['Apply chlorothalonil or mancozeb fungicide','Remove infected lower leaves','Avoid excess nitrogen fertilization','Ensure proper plant spacing'],'prevent':'Crop rotation and resistant varieties'},
    'Potato___Late_blight':          {'cause':'Phytophthora infestans',         'urgency':'CRITICAL','steps':['Apply systemic fungicide immediately','Remove and destroy all infected plants','Avoid overhead irrigation','Harvest tubers early if severe'],'prevent':'Use certified seed potatoes, resistant varieties'},
    'Potato___healthy':              {'cause':'No disease detected',            'urgency':'None',    'steps':['Continue monitoring','Apply preventive fungicide before wet season','Maintain proper hilling'],'prevent':'Regular inspection every 5-7 days'},
    'Tomato___Bacterial_spot':       {'cause':'Xanthomonas vesicatoria bacterium','urgency':'High',  'steps':['Apply copper-based bactericide','Remove infected plant material','Use drip irrigation','Disinfect tools and equipment'],'prevent':'Use disease-free transplants'},
    'Tomato___Early_blight':         {'cause':'Alternaria solani fungus',       'urgency':'Moderate','steps':['Apply chlorothalonil fungicide','Remove lower infected leaves','Mulch around plants to prevent soil splash','Stake plants for better air circulation'],'prevent':'Crop rotation and resistant varieties'},
    'Tomato___Late_blight':          {'cause':'Phytophthora infestans',         'urgency':'CRITICAL','steps':['Apply copper fungicide immediately','Remove and destroy infected plants','Avoid wetting foliage','Improve field drainage'],'prevent':'Resistant varieties, avoid overhead watering'},
    'Tomato___Leaf_Mold':            {'cause':'Passalora fulva fungus',         'urgency':'Moderate','steps':['Improve greenhouse ventilation','Apply fungicide (chlorothalonil)','Reduce humidity below 85%','Remove infected leaves'],'prevent':'Good air circulation and humidity control'},
    'Tomato___Septoria_leaf_spot':   {'cause':'Septoria lycopersici fungus',    'urgency':'Moderate','steps':['Apply mancozeb or chlorothalonil','Remove infected lower leaves immediately','Avoid overhead watering','Mulch soil surface'],'prevent':'Crop rotation, remove plant debris'},
    'Tomato___Spider_mites Two-spotted_spider_mite':{'cause':'Tetranychus urticae mite','urgency':'Moderate','steps':['Apply miticide (abamectin or bifenazate)','Spray water on undersides of leaves','Introduce predatory mites','Avoid dusty conditions'],'prevent':'Monitor regularly, avoid water stress'},
    'Tomato___Target_Spot':          {'cause':'Corynespora cassiicola fungus',  'urgency':'Moderate','steps':['Apply azoxystrobin fungicide','Remove infected plant material','Improve air circulation','Avoid overhead irrigation'],'prevent':'Crop rotation and plant debris removal'},
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus':{'cause':'Begomovirus via whiteflies','urgency':'CRITICAL','steps':['Remove and destroy infected plants immediately','Control whitefly population with insecticide','Use reflective mulches to repel whiteflies','Install insect-proof netting'],'prevent':'Use virus-resistant varieties, control whiteflies'},
    'Tomato___Tomato_mosaic_virus':  {'cause':'Tobamovirus spread by contact', 'urgency':'High',    'steps':['Remove and destroy infected plants','Disinfect all tools with bleach solution','Wash hands before handling plants','Control aphid populations'],'prevent':'Use virus-free seeds, sanitize tools'},
    'Tomato___healthy':              {'cause':'No disease detected',            'urgency':'None',    'steps':['Continue monitoring','Maintain regular fertilization schedule','Ensure adequate water and drainage'],'prevent':'Inspect twice weekly during growing season'},
}

val_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

def denorm(t):
    m = torch.tensor(MEAN).view(3,1,1)
    s = torch.tensor(STD).view(3,1,1)
    return (t*s+m).clamp(0,1)

# ── MODEL DEFINITIONS ─────────────────────────────────────────────────────────
class SEBlock(nn.Module):
    def __init__(self, ch, r=16):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc   = nn.Sequential(nn.Flatten(),nn.Linear(ch,ch//r,bias=False),nn.ReLU(),nn.Linear(ch//r,ch,bias=False),nn.Sigmoid())
    def forward(self, x):
        return x * self.fc(self.pool(x)).view(x.shape[0],x.shape[1],1,1)

class ChannelAtt(nn.Module):
    def __init__(self, ch, r=16):
        super().__init__()
        self.avg=nn.AdaptiveAvgPool2d(1); self.max=nn.AdaptiveMaxPool2d(1)
        self.fc=nn.Sequential(nn.Conv2d(ch,ch//r,1,bias=False),nn.ReLU(),nn.Conv2d(ch//r,ch,1,bias=False))
        self.sig=nn.Sigmoid()
    def forward(self, x):
        return self.sig(self.fc(self.avg(x))+self.fc(self.max(x)))*x

class SpatialAtt(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv=nn.Conv2d(2,1,7,padding=3,bias=False); self.sig=nn.Sigmoid()
    def forward(self, x):
        a=torch.cat([x.mean(1,keepdim=True),x.max(1,keepdim=True).values],1)
        return self.sig(self.conv(a))*x

class CBAM(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.ca=ChannelAtt(ch); self.sa=SpatialAtt()
    def forward(self, x):
        return self.sa(self.ca(x))

class TransBlock(nn.Module):
    def __init__(self, dim, heads=8, mlp_r=4, drop=0.1):
        super().__init__()
        self.n1=nn.LayerNorm(dim)
        self.att=nn.MultiheadAttention(dim,heads,dropout=drop,batch_first=True)
        self.n2=nn.LayerNorm(dim)
        self.mlp=nn.Sequential(nn.Linear(dim,int(dim*mlp_r)),nn.GELU(),nn.Dropout(drop),nn.Linear(int(dim*mlp_r),dim),nn.Dropout(drop))
        self.drop=nn.Dropout(drop)
    def forward(self, x):
        a,_=self.att(self.n1(x),self.n1(x),self.n1(x))
        x=x+self.drop(a)
        return x+self.mlp(self.n2(x))

class CNNModel(nn.Module):
    def __init__(self, num_classes, drop=0.2):
        super().__init__()
        self.backbone=timm.create_model('efficientnet_b3',pretrained=False,features_only=True,out_indices=[4])
        cnn_ch=self.backbone.feature_info[-1]['num_chs']
        self.pool=nn.AdaptiveAvgPool2d(1)
        self.head=nn.Sequential(nn.Flatten(),nn.Linear(cnn_ch,256),nn.GELU(),nn.Dropout(drop),nn.Linear(256,num_classes))
    def forward(self, x):
        return self.head(self.pool(self.backbone(x)[0]))

class ViTModel(nn.Module):
    def __init__(self, num_classes, drop=0.2):
        super().__init__()
        self.vit=timm.create_model('vit_small_patch16_224',pretrained=False,num_classes=0)
        vit_dim=self.vit.embed_dim
        self.norm=nn.LayerNorm(vit_dim)
        self.head=nn.Sequential(nn.Linear(vit_dim,256),nn.GELU(),nn.Dropout(drop),nn.Linear(256,num_classes))
    def forward(self, x):
        tokens=self.vit.forward_features(x)
        return self.head(self.norm(tokens[:,0]))

class CNNViTModel(nn.Module):
    def __init__(self, num_classes, embed=512, heads=8, layers=4, drop=0.2):
        super().__init__()
        self.cnn=timm.create_model('efficientnet_b3',pretrained=False,features_only=True,out_indices=[4])
        cnn_ch=self.cnn.feature_info[-1]['num_chs']
        self.se=SEBlock(cnn_ch); self.cbam=CBAM(cnn_ch)
        self.proj=nn.Sequential(nn.Conv2d(cnn_ch,embed,1,bias=False),nn.BatchNorm2d(embed),nn.GELU())
        self.transformer=nn.Sequential(*[TransBlock(embed,heads,drop=drop) for _ in range(layers)])
        self.norm=nn.LayerNorm(embed)
        self.head=nn.Sequential(nn.Linear(embed,256),nn.GELU(),nn.Dropout(drop),nn.Linear(256,num_classes))
    def forward(self, x):
        f=self.cnn(x)[0]; f=self.se(f); f=self.cbam(f); f=self.proj(f)
        B,C,H,W=f.shape
        t=f.flatten(2).permute(0,2,1)
        t=self.transformer(t)
        return self.head(self.norm(t).mean(1))

# ── GRAD-CAM ──────────────────────────────────────────────────────────────────
class GradCAM:
    def __init__(self, model, layer):
        self.grads=None; self.acts=None
        layer.register_forward_hook(self._save_acts)
        layer.register_full_backward_hook(self._save_grads)
    def _save_acts(self,m,i,o): self.acts=o.detach()
    def _save_grads(self,m,gi,go): self.grads=go[0].detach()
    def get(self, model, x, cls=None):
        self.grads=None; self.acts=None
        model.eval()
        x=x.requires_grad_(True)
        out=model(x)
        if cls is None: cls=out.argmax(1).item()
        model.zero_grad()
        out[0,cls].backward(retain_graph=True)
        if self.grads is None or self.acts is None:
            return np.zeros((7,7)), cls, F.softmax(out,1)[0,cls].item()
        w=self.grads.mean([2,3],keepdim=True)
        cam=F.relu((w*self.acts).sum(1,keepdim=True))
        cam=cam.squeeze().cpu().numpy()
        cam=(cam-cam.min())/(cam.max()-cam.min()+1e-8)
        return cam, cls, F.softmax(out.detach(),1)[0,cls].item()



class EigenCAM:
    def __init__(self, model, layer):
        self.acts = None
        layer.register_forward_hook(lambda m,i,o: setattr(self,'acts',o.detach()))
    def get(self, model, x, cls=None):
        model.eval()
        with torch.no_grad():
            out  = model(x)
            if cls is None: cls = out.argmax(1).item()
            conf = F.softmax(out,1)[0,cls].item()
        acts    = self.acts.squeeze(0)
        C,H,W   = acts.shape
        acts_2d = acts.view(C,H*W).cpu().numpy()
        U,S,Vt  = __import__("numpy").linalg.svd(acts_2d, full_matrices=False)
        cam     = Vt[0].reshape(H,W)
        cam     = (cam-cam.min())/(cam.max()-cam.min()+1e-8)
        return cam, cls, conf

# ── LOAD MODELS ───────────────────────────────────────────────────────────────
@st.cache_resource
def load_models(cnn_path, vit_path, cnnvit_path):
    device=torch.device('cpu')
    models={}
    if cnn_path and os.path.exists(cnn_path):
        m=CNNModel(NUM_CLASSES)
        ck=torch.load(cnn_path,map_location=device)
        m.load_state_dict(ck['state']); m.eval()
        models['CNN (EfficientNet-B3)']=m
    if vit_path and os.path.exists(vit_path):
        m=ViTModel(NUM_CLASSES)
        ck=torch.load(vit_path,map_location=device)
        m.load_state_dict(ck['state']); m.eval()
        models['ViT (ViT-Small)']=m
    if cnnvit_path and os.path.exists(cnnvit_path):
        m=CNNViTModel(NUM_CLASSES)
        ck=torch.load(cnnvit_path,map_location=device)
        m.load_state_dict(ck['state']); m.eval()
        models['CNN-ViT (Proposed)']=m
    return models

# ── INFERENCE ─────────────────────────────────────────────────────────────────
def run_inference(model, img_tensor, model_name):
    model.eval()
    with torch.no_grad():
        out=model(img_tensor.unsqueeze(0))
        pred=out.argmax(1).item()
        conf=F.softmax(out,1)[0,pred].item()
    return pred, conf

def get_vit_attention(model, img_tensor):
    try:
        model.eval()
        img=img_tensor.unsqueeze(0)
        with torch.no_grad():
            x=model.vit.patch_embed(img)
            cls_token=model.vit.cls_token.expand(x.shape[0],-1,-1)
            x=torch.cat((cls_token,x),dim=1)
            x=x+model.vit.pos_embed
            x=model.vit.pos_drop(x)
            attn_map=None
            for idx, block in enumerate(model.vit.blocks):
                B,N,C=x.shape
                qkv=block.attn.qkv(block.norm1(x))
                qkv=qkv.reshape(B,N,3,block.attn.num_heads,C//block.attn.num_heads)
                qkv=qkv.permute(2,0,3,1,4)
                q,k,v=qkv.unbind(0)
                attn=(q@k.transpose(-2,-1))*block.attn.scale
                attn=attn.softmax(dim=-1)
                if idx>=len(model.vit.blocks)-3:
                    attn_map=attn.detach()
                x=block(x)
            out=model.head(model.norm(x[:,0]))
            pred=out.argmax(1).item()
            conf=F.softmax(out,1)[0,pred].item()
        cls_attn=attn_map[0,:,0,1:]
        attn_avg=cls_attn.mean(0).cpu().numpy()
        attn_avg=attn_avg.reshape(14,14)
        attn_avg=(attn_avg-attn_avg.min())/(attn_avg.max()-attn_avg.min()+1e-8)
        return attn_avg, pred, conf
    except:
        return None

def get_gradcam(model, img_tensor, model_name):
    try:
        if 'ViT' in model_name and 'CNN-ViT' not in model_name:
            # ViT — use attention map
            return get_vit_attention(model, img_tensor)
        elif 'CNN-ViT' in model_name:
            # CNN-ViT — use EigenCAM (62% faithfulness vs 26% Grad-CAM)
            layer = dict(model.cnn.named_modules())['blocks.6.0.conv_pwl']
            ec    = EigenCAM(model, layer)
            cam, pred, conf = ec.get(model, img_tensor.unsqueeze(0).clone())
            return cam, pred, conf
        else:
            # CNN only — use standard Grad-CAM (38% faithfulness)
            layer = dict(model.backbone.named_modules())['blocks.6.0.conv_pwl']
            gc    = GradCAM(model, layer)
            cam, pred, conf = gc.get(model, img_tensor.unsqueeze(0).clone().requires_grad_(True))
            return cam, pred, conf
    except:
        return None

def get_severity(cam):
    cam_r=cv2.resize(cam,(224,224))
    ratio=(cam_r>0.3).mean()
    if ratio<0.25:   return 'Mild',     ratio, '#2E7D32'
    elif ratio<0.60: return 'Moderate', ratio, '#E65100'
    else:            return 'Severe',   ratio, '#B71C1C'

def overlay_cam(img_np, cam):
    cam_r=cv2.resize(cam,(224,224))
    heat=mpl_cm.jet(cam_r)[:,:,:3]
    overlay=np.clip(0.55*img_np+0.45*heat,0,1)
    mask=(cam_r>0.3).astype(np.float32)
    disease_reg=img_np*mask[:,:,np.newaxis]
    return overlay, disease_reg

# ── GEMINI API ────────────────────────────────────────────────────────────────
def get_gemini_treatment(api_key, disease_name, severity, confidence):
    try:
        genai.configure(api_key=api_key)
        model=genai.GenerativeModel('gemini-3.6-flash')
        prompt=f"""You are an expert plant pathologist. A crop disease detection AI has identified:
Disease: {disease_name.replace('___',' - ').replace('_',' ')}
Severity: {severity}
Confidence: {confidence:.1%}

Provide a concise agronomic response in this exact format:
CAUSE: [one sentence about the pathogen]
IMMEDIATE ACTION: [2-3 specific treatment steps]
PRECAUTION: [2 prevention measures]
URGENCY: [one word: Low/Moderate/High/Critical]

Keep response under 150 words. Be specific and practical for a farmer."""
        response=model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"Gemini API error: {str(e)}\nUsing local treatment database instead."

# ── EXPORT FUNCTIONS ──────────────────────────────────────────────────────────
def export_csv(results):
    rows=[]
    for r in results:
        rows.append({
            'Image':      r['filename'],
            'Model':      r['model'],
            'Disease':    r['disease'].replace('___',' - ').replace('_',' '),
            'Confidence': f"{r['confidence']:.2%}",
            'Severity':   r['severity'],
            'Affected %': f"{r['ratio']*100:.1f}%",
            'Urgency':    r['urgency'],
        })
    return pd.DataFrame(rows).to_csv(index=False).encode('utf-8')

def export_excel(results):
    rows=[]
    for r in results:
        rows.append({
            'Image':      r['filename'],
            'Model':      r['model'],
            'Disease':    r['disease'].replace('___',' - ').replace('_',' '),
            'Confidence': f"{r['confidence']:.2%}",
            'Severity':   r['severity'],
            'Affected %': f"{r['ratio']*100:.1f}%",
            'Urgency':    r['urgency'],
            'Treatment':  ' | '.join(r['steps']),
            'Prevention': r['prevent'],
        })
    df=pd.DataFrame(rows)
    buf=io.BytesIO()
    with pd.ExcelWriter(buf,engine='openpyxl') as writer:
        df.to_excel(writer,index=False,sheet_name='Results')
    return buf.getvalue()

def export_word(results):
    doc=Document()
    doc.add_heading('Crop Disease Detection Report',0)
    doc.add_paragraph(f'Total images analyzed: {len(set(r["filename"] for r in results))}')
    doc.add_paragraph(f'Models used: CNN, ViT, CNN-ViT')
    doc.add_paragraph('')
    for r in results:
        doc.add_heading(f'{r["filename"]} — {r["model"]}',level=2)
        doc.add_paragraph(f'Disease    : {r["disease"].replace("___"," - ").replace("_"," ")}')
        doc.add_paragraph(f'Confidence : {r["confidence"]:.2%}')
        doc.add_paragraph(f'Severity   : {r["severity"]} ({r["ratio"]*100:.1f}% affected)')
        doc.add_paragraph(f'Urgency    : {r["urgency"]}')
        doc.add_paragraph('Treatment steps:')
        for step in r['steps']:
            doc.add_paragraph(f'  • {step}',style='List Bullet')
        doc.add_paragraph(f'Prevention : {r["prevent"]}')
        doc.add_paragraph('')
    buf=io.BytesIO()
    doc.save(buf)
    return buf.getvalue()

# ── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('### 🌿 Model Paths')
    st.caption('Enter full path to your saved .pth files')
    cnn_path    = st.text_input('CNN model path',    placeholder='/path/to/cnn_model.pth')
    vit_path    = st.text_input('ViT model path',    placeholder='/path/to/vit_model.pth')
    cnnvit_path = st.text_input('CNN-ViT model path',placeholder='/path/to/cnnvit_model.pth')
    st.markdown('---')
    st.markdown('### 🤖 Gemini API')
    gemini_key  = st.text_input('Gemini API Key',type='password',placeholder='AIza...')
    use_gemini  = st.toggle('Use Gemini for treatment',value=False)
    st.markdown('---')
    st.markdown('### 📊 Dataset Info')
    st.markdown("""
| Detail | Value |
|---|---|
| Dataset | PlantVillage |
| Crops | 5 |
| Classes | 23 |
| Train images | 43,035 |
| Valid images | 10,758 |
| CNN accuracy | 99.73% |
| ViT accuracy | 99.43% |
| CNN-ViT accuracy | 99.67% |
| CNN faithfulness | 38% |
| ViT faithfulness | 6% |
| CNN-ViT faithfulness | 26% |
""")

# ── MAIN ──────────────────────────────────────────────────────────────────────
st.markdown('<div class="main-title">🌿 Crop Disease Detection System</div>',
            unsafe_allow_html=True)
st.markdown('<div class="sub-title">CNN · ViT · CNN-ViT Hybrid | Explainable AI + Severity + Treatment</div>',
            unsafe_allow_html=True)
st.markdown('---')

if not any([cnn_path, vit_path, cnnvit_path]):
    st.info('Enter at least one model path in the sidebar to get started.')
    st.stop()

with st.spinner('Loading models...'):
    models=load_models(
        cnn_path    if cnn_path    else '',
        vit_path    if vit_path    else '',
        cnnvit_path if cnnvit_path else ''
    )

if not models:
    st.error('No models loaded. Check paths in sidebar.')
    st.stop()

st.success(f'Loaded {len(models)} model(s): {", ".join(models.keys())}')

st.markdown('### 📤 Upload Leaf Images (up to 5)')
uploaded=st.file_uploader(
    'Select leaf images',
    type=['jpg','jpeg','png'],
    accept_multiple_files=True
)

if not uploaded:
    st.markdown("""
    <div style="background:#E8F5E9;border-radius:10px;padding:20px;
    text-align:center;color:#2E7D32">
    📤 Upload leaf images above to start diagnosis
    </div>""", unsafe_allow_html=True)
    st.stop()

if len(uploaded)>5:
    st.warning('Maximum 5 images. Only first 5 will be processed.')
    uploaded=uploaded[:5]

all_results=[]

for img_file in uploaded:
    st.markdown(f'---\n### 📷 {img_file.name}')

    pil_img   = Image.open(img_file).convert('RGB')
    pil_img   = pil_img.resize((224,224))
    img_np    = np.array(pil_img).astype(np.float32)/255.0
    img_tensor= val_tf(pil_img)

    col_orig, col_info = st.columns([1,2])
    with col_orig:
        st.image(pil_img, caption='Original leaf', use_container_width=True)

    model_results={}
    for model_name, model in models.items():
        pred, conf  = run_inference(model, img_tensor, model_name)
        cam_result  = get_gradcam(model, img_tensor, model_name)

        if cam_result:
            cam,pred_cam,conf_cam = cam_result
            sev,ratio,sev_color  = get_severity(cam)
            overlay,disease_reg  = overlay_cam(img_np, cam)
        else:
            cam,sev,ratio,sev_color = None,'N/A',0.0,'#555'
            overlay,disease_reg = img_np,img_np

        treat=TREATMENTS.get(CLASS_NAMES[pred],{})
        model_results[model_name]={
            'pred':pred,'conf':conf,'cam':cam,
            'overlay':overlay,'disease_reg':disease_reg,
            'sev':sev,'ratio':ratio,'sev_color':sev_color,
            'treat':treat
        }
        all_results.append({
            'filename':  img_file.name,
            'model':     model_name,
            'disease':   CLASS_NAMES[pred],
            'confidence':conf,
            'severity':  sev,
            'ratio':     ratio,
            'urgency':   treat.get('urgency','N/A'),
            'steps':     treat.get('steps',[]),
            'prevent':   treat.get('prevent',''),
        })

    best_name='CNN-ViT (Proposed)' if 'CNN-ViT (Proposed)' in model_results else list(model_results.keys())[0]
    best=model_results[best_name]
    disease_display=CLASS_NAMES[best['pred']].replace('___',' — ').replace('_',' ')

    with col_info:
        st.markdown(f"""
        <div class="metric-box">
            <div class="metric-label">Disease Detected</div>
            <div class="metric-value">{disease_display}</div>
        </div>
        <div class="metric-box">
            <div class="metric-label">Confidence Score (CNN-ViT)</div>
            <div class="metric-value">{best['conf']:.1%}</div>
        </div>
        <div class="metric-box">
            <div class="metric-label">Severity · Affected Area</div>
            <div class="metric-value" style="color:{best['sev_color']}">
            {best['sev']} — {best['ratio']*100:.1f}%</div>
        </div>
        <div class="metric-box">
            <div class="metric-label">Cause</div>
            <div class="metric-value" style="font-size:1rem">
            {best['treat'].get('cause','N/A')}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('#### Model Comparison')
    cols=st.columns(len(model_results))
    acc_map   ={'CNN (EfficientNet-B3)':'99.73%','ViT (ViT-Small)':'99.43%','CNN-ViT (Proposed)':'99.67%'}
    faith_map ={'CNN (EfficientNet-B3)':'38%','ViT (ViT-Small)':'6%','CNN-ViT (Proposed)':'26%'}

    for col,(mname,mres) in zip(cols,model_results.items()):
        with col:
            st.markdown(f'<div class="model-header">{mname}</div>',
                        unsafe_allow_html=True)
            st.caption(f"Accuracy: {acc_map.get(mname,'—')} | Faithfulness: {faith_map.get(mname,'—')}")
            st.metric('Confidence', f"{mres['conf']:.1%}")
            st.metric('Severity',   mres['sev'])

            if mres['cam'] is not None:
                tab1,tab2,tab3=st.tabs(['Heatmap','Disease Region','Background'])
                with tab1:
                    st.image(mres['overlay'], use_container_width=True)
                with tab2:
                    st.image(mres['disease_reg'], use_container_width=True)
                with tab3:
                    cam_r=cv2.resize(mres['cam'],(224,224))
                    bg=img_np*(1-(cam_r>0.3).astype(np.float32))[:,:,np.newaxis]
                    st.image(np.clip(bg,0,1), use_container_width=True)

    st.markdown('#### Treatment Recommendation')
    treat=best['treat']

    if use_gemini and gemini_key:
        with st.spinner('Getting AI treatment from Gemini...'):
            gemini_text=get_gemini_treatment(
                gemini_key,CLASS_NAMES[best['pred']],
                best['sev'],best['conf']
            )
        st.markdown(
            f'<div class="treatment-box">🤖 <b>Gemini AI Recommendation</b>'
            f'<br><br>{gemini_text}</div>',
            unsafe_allow_html=True)
    else:
        urgency_color={
            'None':'#2E7D32','Moderate':'#E65100',
            'High':'#C62828','CRITICAL':'#B71C1C'
        }.get(treat.get('urgency',''),'#555')
        steps_html='<br>'.join([f"&nbsp;&nbsp;• {s}" for s in treat.get('steps',[])])
        st.markdown(f"""
        <div class="treatment-box">
        <b>⚠️ Urgency:</b>
        <span style="color:{urgency_color};font-weight:700">
        {treat.get('urgency','N/A')}</span><br><br>
        <b>🔬 Treatment Steps:</b><br>{steps_html}<br><br>
        <b>🛡️ Prevention:</b> {treat.get('prevent','N/A')}
        </div>""", unsafe_allow_html=True)

# ── EXPORT ────────────────────────────────────────────────────────────────────
if all_results:
    st.markdown('---')
    st.markdown('### 📥 Export Results')
    c1,c2,c3=st.columns(3)
    with c1:
        st.download_button('📄 Download CSV',
            data=export_csv(all_results),
            file_name='crop_disease_results.csv',
            mime='text/csv',
            use_container_width=True)
    with c2:
        st.download_button('📊 Download Excel',
            data=export_excel(all_results),
            file_name='crop_disease_results.xlsx',
            mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
            use_container_width=True)
    with c3:
        st.download_button('📝 Download Word',
            data=export_word(all_results),
            file_name='crop_disease_report.docx',
            mime='application/vnd.openxmlformats-officedocument.wordprocessingml.document',
            use_container_width=True)

    st.markdown('### 📊 Summary Table')
    df=pd.DataFrame([{
        'Image':      r['filename'],
        'Model':      r['model'],
        'Disease':    r['disease'].replace('___',' — ').replace('_',' '),
        'Confidence': f"{r['confidence']:.1%}",
        'Severity':   r['severity'],
        'Affected %': f"{r['ratio']*100:.1f}%",
        'Urgency':    r['urgency'],
    } for r in all_results])
    st.dataframe(df, use_container_width=True)
