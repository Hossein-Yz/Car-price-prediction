"""Car Price Studio | streamlit run Car_price_streamlit.py"""
from pathlib import Path
import json
import html
import base64
import time

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parent
CAR_NAMES = {'206': 'Peugeot 206', '207': 'Peugeot 207', 'sportage': 'Kia Sportage'}
CAR_LABELS = {'206': 'پژو ۲۰۶', '207': 'پژو ۲۰۷', 'sportage': 'کیا اسپورتیج'}
CAR_COLORS = {'سفید': '#e9edf4', 'مشکی': '#202631', 'نقره ای': '#aeb9c8', 'نقره‌ای': '#aeb9c8',
              'خاکستری': '#8895a8', 'نوک مدادی': '#485364', 'قرمز': '#ce4253', 'آبی': '#367fda',
              'سرمه ای': '#263c69', 'سبز': '#418873', 'زرد': '#f0bd55', 'سفید صدفی': '#f1ece4'}

st.set_page_config(page_title='تخمین قیمت خودرو | Car Price Studio', page_icon='🚘', layout='wide', initial_sidebar_state='collapsed')

@st.cache_resource
def load_estimator():
    saved = joblib.load(ROOT / 'Car_Price_Prediction.joblib')
    return saved['model'], saved['features'], saved

@st.cache_data
def load_car_data():
    datasets = {}
    for car in CAR_NAMES:
        frame = pd.read_csv(ROOT / 'datasets' / f'divar_{car}.csv')
        for field in ('model', 'color', 'gearbox'):
            values = frame[field].astype('string').str.strip()
            values = values.replace('', pd.NA).fillna('Unknown')
            frame[field] = values.astype(str)
        frame['year'] = pd.to_numeric(frame['year'], errors='coerce')
        frame = frame.dropna(subset=['year'])
        datasets[car] = frame
    return datasets


def asset_data(path):
    raw = path.read_bytes()
    mime = 'image/jpeg' if path.suffix.lower() in ('.jpg', '.jpeg') else 'image/svg+xml'
    return f'data:{mime};base64,' + base64.b64encode(raw).decode('ascii')


def style(theme):
    dark = True
    c = ({'bg':'#111c2b','bg2':'#18273a','surface':'#1a2a3e','surface2':'#21334a',
          'ink':'#f3f7ff','muted':'#9caec7','border':'#34485f','accent':'#64b5ff',
          'accent2':'#7bd9ee','shadow':'rgba(0,0,0,.25)','field':'#17283c','logo':'#fff'} if dark else
         {'bg':'#f3f7fd','bg2':'#eaf1fb','surface':'#ffffff','surface2':'#f5f8fe',
          'ink':'#14243b','muted':'#52647d','border':'#d9e4f2','accent':'#145dc7',
          'accent2':'#157aa8','shadow':'rgba(24,57,97,.09)','field':'#fff','logo':'#14243b'})
    css = '''
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Vazirmatn:wght@400;500;600;700;800;900&display=swap');
    :root {--bg:BG;--bg2:BG2;--surface:SURFACE;--surface2:SURFACE2;--ink:INK;--muted:MUTED;--border:BORDER;--accent:ACCENT;--accent2:ACCENT2;--shadow:SHADOW;--field:FIELD;--logo:LOGO;}
    html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stSidebar"],
    input,button,textarea,select, [data-baseweb="select"], [data-testid="stWidgetLabel"],
    [data-testid="stMarkdownContainer"] {font-family:'Vazirmatn',Tahoma,Arial,sans-serif!important;}
    .stApp {direction:rtl; color:var(--ink)!important; background:radial-gradient(ellipse at 72% -14%,rgba(72,151,238,.12),transparent 42%),linear-gradient(140deg,var(--bg),var(--bg2))!important;}
    [data-testid="stAppViewContainer"] {background:transparent!important;}
    [data-testid="stHeader"] {background:transparent!important;height:2.5rem;}
    .block-container {max-width:1120px!important;padding-top:1.25rem!important;padding-bottom:2.5rem!important;}
    [data-testid="stSidebar"] {background:var(--surface)!important;border-left:1px solid var(--border)!important;border-right:0!important;}
    [data-testid="stSidebar"] > div:first-child {padding-top:1.8rem!important;}
    [data-testid="stSidebar"] * {color:var(--ink)!important;}
    .sidebar-logo {display:flex;align-items:center;gap:12px;margin:4px 0 25px;padding:15px;border-radius:18px;background:var(--surface2);border:1px solid var(--border);direction:rtl}
    .sidebar-logo .mark {width:43px;height:43px;border-radius:13px;background:linear-gradient(135deg,#3186ee,#4fd2eb);display:grid;place-items:center;font-size:24px;color:#fff}
    .sidebar-logo b{font-size:16px}.sidebar-logo small{display:block;font-size:10px;color:var(--muted)!important;direction:ltr;text-align:right}
    .sidebar-title{font-size:12px!important;font-weight:800!important;color:var(--muted)!important;margin:22px 0 8px!important}
    h1,h2,h3,h4,p,label,small,span,[data-testid="stMarkdownContainer"]{color:var(--ink)}
    [data-testid="stWidgetLabel"] p {color:var(--ink)!important;font-size:13px!important;font-weight:700!important}
    [data-testid="stCaptionContainer"] p {color:var(--muted)!important}
    [data-testid="stVerticalBlock"] {gap:.75rem}
    .app-top{display:flex;justify-content:space-between;align-items:center;gap:15px;margin-bottom:18px;direction:rtl}
    .app-title{font-size:22px;font-weight:900;letter-spacing:-.6px;color:var(--ink)}
    .app-sub{font-size:11px;letter-spacing:2px;color:var(--muted);direction:ltr;text-align:right}
    .eyebrow{display:inline-flex;align-items:center;gap:7px;padding:6px 13px;border-radius:30px;border:1px solid var(--border);background:var(--surface2);font-size:11px;font-weight:800;color:var(--accent)}
    .hero{padding:26px 32px 20px;border:1px solid var(--border);border-radius:26px;background:linear-gradient(115deg,var(--surface),var(--surface2));box-shadow:0 14px 40px var(--shadow);margin-bottom:16px;position:relative;overflow:hidden}
    .hero:before{content:'';position:absolute;left:-85px;top:-100px;width:300px;height:300px;background:radial-gradient(circle,rgba(61,153,248,.13),transparent 65%);pointer-events:none}
    .hero h1{font-size:clamp(25px,3.2vw,38px);font-weight:900;color:var(--ink)!important;margin:13px 0 7px;line-height:1.5}
    .hero p{font-size:13px;color:var(--muted)!important;margin:0;line-height:2}
    .steps{display:flex;align-items:center;gap:8px;margin:12px 0 20px;flex-wrap:wrap}
    .step{border:1px solid var(--border);border-radius:30px;padding:7px 13px;color:var(--muted);font-size:11px;font-weight:700;background:var(--surface)}
    .step.active{background:var(--accent);color:#fff;border-color:var(--accent)}
    .step-sep{color:var(--muted);font-size:12px}
    .section-title{font-size:19px;font-weight:900;margin:15px 0 5px;color:var(--ink)}
    .section-hint{font-size:12px;color:var(--muted);margin-bottom:13px}
    .card{background:var(--surface);border:1px solid var(--border);border-radius:22px;padding:20px;box-shadow:0 8px 24px var(--shadow);text-align:center;min-height:230px;transition:transform .2s,border-color .2s}
    .card:hover{transform:translateY(-3px);border-color:var(--accent)}
    .card .logo{height:102px;display:flex;align-items:center;justify-content:center;margin:7px 0 15px}
    .card .logo img{height:87px;max-width:80%;object-fit:contain;filter:none}
    .card .name{font-size:22px;letter-spacing:2px;font-weight:900;color:var(--ink);direction:ltr}
    .card .desc{font-size:12px;color:var(--muted);margin-top:5px}
    .car-card{min-height:255px}.car-card img{width:100%;height:150px;object-fit:contain;filter:drop-shadow(0 15px 12px rgba(0,0,0,.13))}
    .car-card .name{font-size:21px;margin-top:6px}
    [data-testid="stButton"] button,[data-testid="stFormSubmitButton"] button{min-height:47px;border-radius:13px!important;font-size:13px!important;font-weight:800!important;transition:transform .16s,box-shadow .16s!important}
    [data-testid="stButton"] button:hover,[data-testid="stFormSubmitButton"] button:hover{transform:translateY(-1px);box-shadow:0 5px 16px var(--shadow)}
    [data-testid="stButton"] button[kind="primary"],[data-testid="stFormSubmitButton"] button[kind="primary"]{background:linear-gradient(115deg,#1966d3,#338be9)!important;border:0!important;color:#fff!important}
    [data-testid="stButton"] button[kind="secondary"]{background:var(--surface)!important;border:1px solid var(--border)!important;color:var(--ink)!important}
    [data-testid="stButton"] button p,[data-testid="stFormSubmitButton"] button p{color:inherit!important}
    [data-testid="stForm"]{background:var(--surface);border:1px solid var(--border);border-radius:23px;padding:22px 24px;box-shadow:0 10px 32px var(--shadow)}
    [data-baseweb="select"]>div,[data-baseweb="input"]>div{background:var(--field)!important;border:1px solid var(--border)!important;border-radius:12px!important;color:var(--ink)!important;min-height:47px}
    [data-baseweb="select"] *,[data-baseweb="input"] *{color:var(--ink)!important}
    [data-baseweb="popover"] *{font-family:'Vazirmatn',Tahoma,sans-serif!important}
    [data-testid="stNumberInput"] input{direction:ltr;text-align:right}
    .form-header{display:flex;gap:16px;align-items:center;background:var(--surface2);border:1px solid var(--border);padding:13px 16px;border-radius:18px;margin:0 0 10px}
    .form-header img{width:185px;height:104px;object-fit:cover;border-radius:13px}
    .form-header b{font-size:20px;color:var(--ink)}.form-header small{display:block;color:var(--muted);font-size:11px;margin-top:5px}
    .info{padding:12px 16px;background:var(--surface2);border:1px solid var(--border);border-radius:13px;color:var(--muted);font-size:12px;line-height:2}
    .footer{text-align:center;color:var(--muted);font-size:11px;margin:25px 0 5px}
    [data-testid="stSidebar"] [data-testid="stRadio"] label p{color:var(--ink)!important}
    @media(max-width:650px){.block-container{padding:1rem .9rem 2rem!important}.hero{padding:20px}.card{padding:13px;min-height:200px}.card .logo{height:75px}.card .logo img{height:65px}.car-card img{height:100px}.card .name{font-size:16px}.form-header img{width:105px;height:65px}.form-header b{font-size:16px}.app-title{font-size:18px}}
    /* Floating navigation: independent of Streamlit's vertical layout */
    .st-key-nav_home, .st-key-nav_back {
        position: fixed !important;
        right: 18px !important;
        z-index: 99990 !important;
        width: 126px !important;
        margin: 0 !important;
        padding: 0 !important;
    }
    .st-key-nav_home {top: 68px !important;}
    .st-key-nav_back {top: 115px !important;}
    .st-key-nav_home button, .st-key-nav_back button {
        width: 100% !important; min-height: 37px !important;
        background: #23364f !important; color: #f3f7ff !important;
        border: 1px solid #4a6484 !important; border-radius: 12px !important;
        box-shadow: 0 8px 24px rgba(0,0,0,.32) !important;
        font-size: 12px !important;
    }
    .st-key-nav_home button:hover, .st-key-nav_back button:hover {
        background: #31547c !important; border-color: #75b9ff !important;
    }
    @media(max-width:650px) {
        .st-key-nav_home, .st-key-nav_back {right: 10px !important; width: 104px !important;}
        .st-key-nav_home {top: 57px !important;}
        .st-key-nav_back {top: 99px !important;}
        .st-key-nav_home button, .st-key-nav_back button {font-size: 11px !important; min-height: 35px !important;}
    }
    /* Focused, compact studio layout */
    [data-testid="stSidebar"], [data-testid="collapsedControl"]{display:none!important}
    [data-testid="stHeader"]{height:3rem!important;pointer-events:none}
    [data-testid="stToolbar"]{display:none!important}
    .block-container{max-width:1000px!important;padding-top:1.6rem!important}
    .app-top{margin:0 0 8px!important;padding:0 24px 0 0;max-width:calc(100% - 130px)}
    .app-title{font-size:19px!important;letter-spacing:-.3px}
    .app-sub{font-size:9px!important;letter-spacing:1.4px}
    .hero{padding:17px 24px 14px!important;margin-bottom:8px!important;border-radius:19px!important}
    .hero h1{font-size:clamp(22px,2.6vw,30px)!important;line-height:1.65!important;letter-spacing:-.5px;margin:5px 0!important}
    .hero p{font-size:12px!important;line-height:1.8!important}
    .hero .eyebrow{font-size:10px;padding:4px 10px}
    .steps{margin:8px 0 12px!important}
    .step{padding:5px 10px!important}
    .card{min-height:190px!important;padding:13px 17px!important;border-radius:19px!important}
    .card .logo{height:83px!important;margin:4px 0 10px!important}
    .card .logo img{height:72px!important}
    .car-card{min-height:210px!important}
    .car-card img{height:156px!important;object-fit:contain!important;border-radius:13px}
    .form-header{margin:0 0 8px!important;padding:8px 14px!important}
    .form-header b{font-size:19px!important;letter-spacing:0!important}
    [data-testid="stForm"]{padding:17px 20px!important}
    .back-row{margin:4px 0 10px}
    .footer{margin:14px 0 0!important}
    @media(max-width:650px){.app-top{max-width:100%;padding:0 16px 0 0}.app-top .eyebrow{display:none}.hero{padding:14px 17px!important}.hero h1{font-size:22px!important}.car-card img{height:100px!important}}
    .hero h1,.form-header b{font-family:'Vazirmatn',Tahoma,sans-serif!important;font-weight:800!important;letter-spacing:0!important}
    .hero h1{font-size:clamp(21px,2.4vw,28px)!important}
    .car-card img{filter:none!important;object-fit:cover!important;border-radius:14px}
    .car-card{overflow:hidden}
    [data-testid="stButton"] button[kind="secondary"]{border:1px solid #5292d7!important;background:#203952!important;color:#f5faff!important}
    [data-testid="stButton"] button[kind="secondary"]:hover{border-color:#7ccaff!important;background:#2b4b6c!important}
    /* Compact Peugeot model chooser: keep both choices visible on arrival. */
    .car-card{min-height:0!important;padding:10px 14px 9px!important;border-radius:16px!important}
    .car-card img{display:block!important;width:100%!important;max-width:235px!important;height:94px!important;object-fit:contain!important;margin:0 auto 3px!important;border-radius:10px!important}
    .car-card .name{font-size:17px!important;line-height:1.35!important;margin:1px 0!important}
    .car-card .desc{font-size:11px!important;margin:0!important;line-height:1.35!important}
    .car-card + div{margin-top:0!important}
    @media(max-width:650px){
      .car-card{padding:9px 7px!important}
      .car-card img{max-width:150px!important;height:76px!important}
      .car-card .name{font-size:14px!important}
      .car-card .desc{font-size:10px!important}
    }
    </style>
    '''
    for key in sorted(c, key=len, reverse=True):
        css = css.replace(key.upper(), c[key])
    st.markdown(css,unsafe_allow_html=True)


def go(page,car=None):
    st.session_state.page=page
    if car is not None:st.session_state.car=car
    st.rerun()


def build_row(car, trim, color, gearbox, year, mileage, features):
    reference_year = 2026 if car == 'sportage' else 1405
    age = reference_year - int(year)
    if not 0 <= age <= 40:
        raise ValueError('سال تولید خارج از محدوده داده‌های آموزشی است.')

    mileage_1000 = mileage / 1000
    row = {
        'car_group': car,
        'model': trim,
        'color': color,
        'gearbox': gearbox,
        'car_age': age,
        'mileage_1000': mileage_1000,
    }
    # Only the selected car receives nonzero interaction features.
    for car_group in CAR_NAMES:
        belongs = int(car_group == car)
        row[f'age_{car_group}'] = age * belongs
        row[f'mileage_{car_group}'] = mileage_1000 * belongs
        row[f'logmile_{car_group}'] = np.log1p(mileage_1000) * belongs
        row[f'new_{car_group}'] = int(mileage < 1000) * belongs

    return pd.DataFrame([row])[features]


def topbar():
    st.markdown('<div class="app-top"><div><div class="app-title">تخمین قیمت خودرو</div><div class="app-sub">CAR PRICE STUDIO / AI ESTIMATION</div></div><span class="eyebrow">✦ تحلیل داده‌محور قیمت</span></div>',unsafe_allow_html=True)


def breadcrumb(current):
    steps=[('۱. انتخاب برند','brands'),('۲. انتخاب خودرو','models'),('۳. مشخصات خودرو','form'),('۴. نتیجه تخمین','result')]
    if st.session_state.get('car')=='sportage':steps=[steps[0],steps[2],steps[3]]
    pieces=[]
    for i,(label,page) in enumerate(steps):
        if i:pieces.append('<span class="step-sep">←</span>')
        pieces.append(f'<span class="step {"active" if current==page else ""}">{label}</span>')
    st.markdown('<div class="steps">'+''.join(pieces)+'</div>',unsafe_allow_html=True)


def hero(kicker,title,subtitle):
    st.markdown(f'<div class="hero"><span class="eyebrow">{html.escape(kicker)}</span><h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p></div>',unsafe_allow_html=True)


def brand_card(brand,description,logo_url):
    # Official-style marks are loaded from Simple Icons; if offline, brand name remains visible.
    st.markdown(f'<div class="card"><div class="logo"><img src="{logo_url}" alt="{brand} logo" loading="eager" /></div><div class="name">{brand}</div><div class="desc">{description}</div></div>',unsafe_allow_html=True)


def brands():
    hero('شروع یک انتخاب هوشمند','خودروی شما، یک تخمین سریع','برای شروع، برند خودرو را انتخاب کنید. در چند قدم ساده قیمت تخمینی را دریافت خواهید کرد.')
    breadcrumb('brands')
    a,b=st.columns(2,gap='medium')
    with a:
        brand_card('PEUGEOT','پژو ۲۰۶ و پژو ۲۰۷','https://cdn.simpleicons.org/peugeot/1967D2')
        if st.button('انتخاب PEUGEOT  ←',key='choose_peugeot',type='primary',use_container_width=True):go('models')
    with b:
        brand_card('KIA','اسپورتیج','https://cdn.simpleicons.org/kia/1967D2')
        if st.button('انتخاب KIA  ←',key='choose_kia',type='primary',use_container_width=True):go('form','sportage')


def model_card(car):
    image=asset_data(ROOT/'assets'/f'{car}.jpg')
    st.markdown(f'<div class="card car-card"><img src="{image}" alt="{CAR_NAMES[car]}"/><div class="name">{CAR_NAMES[car]}</div><div class="desc">{CAR_LABELS[car]}</div></div>',unsafe_allow_html=True)


def models():
    hero('خانواده PEUGEOT','مدل پژوی خود را انتخاب کنید','مدل خودرو را انتخاب کنید تا فرم مخصوص آن نمایش داده شود.')
    breadcrumb('models')
    a,b=st.columns(2,gap='medium')
    with a:
        model_card('206')
        if st.button('انتخاب پژو ۲۰۶  ←',type='primary',use_container_width=True):go('form','206')
    with b:
        model_card('207')
        if st.button('انتخاب پژو ۲۰۷  ←',type='primary',use_container_width=True):go('form','207')



def form_page(data,model,features):
    car=st.session_state.car
    hero('مرحله ثبت مشخصات',f'اطلاعات {CAR_LABELS[car]}','اطلاعات را وارد کنید تا قیمت بر اساس مدل آموزش‌دیده محاسبه شود.')
    breadcrumb('form')
    st.markdown(f'<div class="form-header"><img src="{asset_data(ROOT/"assets"/f"{car}.jpg")}" alt="car"><div><b>{CAR_NAMES[car]}</b><small>اطلاعات خودرو را دقیق وارد کنید</small></div></div>',unsafe_allow_html=True)
    frame=data[car]
    trims=sorted(frame['model'].unique().tolist())
    if car=='206':
        trims=sorted(trims,key=lambda x:(0 if x.startswith('تیپ') else 1,int(''.join(filter(str.isdigit,x)) or '0')))

    years=sorted(frame['year'].astype(int).unique().tolist(),reverse=True)
    color_preferences={
        '206':['سفید','مشکی','نقره ای','نوک مدادی','بژ','سایر'],
        '207':['سفید','مشکی','تیتانیوم','قرمز','طوسی','نوک مدادی','نقره ای','سایر'],
        'sportage':['سفید','مشکی','نقره ای','نوک مدادی','تیتانیوم','طوسی','قرمز','سایر']
    }
    existing=set(frame['color'].unique())
    colors=[v for v in color_preferences[car] if v in existing or v=='سایر']

    gears=sorted(frame['gearbox'].unique().tolist())
    with st.form('car_information',border=True):
        trim=st.selectbox('تیپ / مدل خودرو',trims,index=None,placeholder='تیپ خودرو را انتخاب کنید')
        c1,c2=st.columns(2,gap='medium')
        with c1:
            year=st.selectbox('سال تولید',years,index=None,placeholder='سال تولید را انتخاب کنید')
            color=st.selectbox('رنگ خودرو',colors,index=None,placeholder='رنگ خودرو را انتخاب کنید')
        with c2:
            gearbox=st.selectbox('گیربکس',gears,index=None,placeholder='نوع گیربکس را انتخاب کنید')
            mileage=st.text_input('کارکرد (کیلومتر)',value='',placeholder='مثلاً 85000')
        submitted=st.form_submit_button('✨ محاسبه قیمت تخمینی',type='primary',use_container_width=True)
    st.markdown('<div class="info">ⓘ مبلغ نمایش‌داده‌شده، قیمت تخمینی مدل است.</div>',unsafe_allow_html=True)
    if submitted:
        try:
            if any(v is None for v in (trim,year,color,gearbox)):
                raise ValueError('لطفاً تمام گزینه‌های مشخصات خودرو را انتخاب کنید.')
            mileage_text=mileage.strip().replace(',','').replace('٬','').translate(str.maketrans('۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩','01234567890123456789'))
            if not mileage_text.isdigit() or int(mileage_text)>2_000_000:
                raise ValueError('کارکرد را به صورت عددی بین صفر و دو میلیون وارد کنید.')
            mileage=int(mileage_text)
            x=build_row(car,trim,color,gearbox,year,mileage,features)
            price=float(model.predict(x)[0])
            if not np.isfinite(price) or price<=0:
                st.error('مدل برای این مشخصات قیمت معتبر تولید نکرد. لطفاً اطلاعات دیگری انتخاب کنید.')
            else:
                st.session_state.prediction=round(price / 1_000_000) * 1_000_000
                st.session_state.selection={'car':car,'trim':trim,'color':color,'gearbox':gearbox,'year':int(year),'mileage':int(mileage)}
                go('loading')
        except Exception as ex:st.error(f'خطا در محاسبه قیمت: {ex}')




def loading():
    item = st.session_state.get('selection')
    if not item:
        go('brands')
        return
    car = item['car']
    hero('مرحله پایانی', 'در حال تخمین قیمت خودروی شما', 'لطفاً چند لحظه منتظر بمانید')
    breadcrumb('result')
    picture = asset_data(ROOT / 'assets' / f'{car}.jpg')
    st.markdown(f"""
    <div style="max-width:520px;margin:0 auto 10px;padding:14px 16px 8px;
        background:linear-gradient(135deg,#1d3047,#233a53);border:1px solid #3a536f;
        border-radius:22px;text-align:center">
      <img src="{picture}" alt="{html.escape(CAR_NAMES[car])}"
           style="display:block;width:min(100%,330px);height:160px;object-fit:contain;margin:0 auto 4px;border-radius:12px" />
      <div style="font-size:14px;color:#cbd9ec;margin:5px 0 2px">در حال محاسبه قیمت {html.escape(CAR_LABELS[car])}</div>
    </div>""", unsafe_allow_html=True)
    # Progress is shown on the next screen, immediately BELOW the selected car photo.
    _, center, _ = st.columns([1, 2.4, 1])
    with center:
        progress = st.progress(0, text='در حال محاسبه قیمت... ۰٪')
        for percent in range(1, 101):
            time.sleep(0.03)
            progress.progress(percent, text=f'در حال محاسبه قیمت... {percent}٪')
    go('result')


def result():
    item = st.session_state.get('selection')
    if not item:
        go('brands')
    car = item['car']
    hero('مرحله پایانی', 'تخمین قیمت خودروی شما', 'نتیجه تخمین قیمت بر اساس مشخصات ثبت‌شده')
    breadcrumb('result')
    picture = asset_data(ROOT / 'assets' / f'{car}.jpg')
    price = int(st.session_state.prediction)
    st.markdown(f"""
    <div style="max-width:670px;margin:0 auto 15px;padding:18px 20px;
        background:linear-gradient(135deg,#1d3047,#233a53);border:1px solid #3a536f;
        border-radius:22px;text-align:center;box-shadow:0 15px 35px rgba(0,0,0,.18)">
      <img src="{picture}" alt="{html.escape(CAR_NAMES[car])}"
           style="display:block;width:min(100%,360px);height:155px;object-fit:contain;margin:0 auto 7px;border-radius:12px" />
      <div style="font-size:13px;color:#aebfd5;margin:8px 0">قیمت تخمینی {html.escape(CAR_LABELS[car])}</div>
      <div style="font-size:clamp(26px,4vw,38px);font-weight:900;color:#f3f7ff;direction:rtl">
        {price:,} <span style="font-size:17px;color:#7dc7ff">تومان</span>
      </div>
    </div>""", unsafe_allow_html=True)
    st.markdown(f'<div class="info">🚘 {html.escape(CAR_NAMES[car])} &nbsp; | &nbsp; {html.escape(item["trim"])} &nbsp; | &nbsp; سال {item["year"]} &nbsp; | &nbsp; {item["mileage"]:,} کیلومتر</div>', unsafe_allow_html=True)
    if st.button('↻ تخمین دوباره همین خودرو', type='primary', use_container_width=True):
        go('form', car)


def main():
    st.session_state.setdefault('page','brands')
    style('dark')
    topbar()
    try:
        model,features,_=load_estimator()
        data=load_car_data()
    except Exception as ex:
        st.error(f'فایل مدل یا دیتاست بارگذاری نشد: {ex}')
        st.stop()
    page=st.session_state.page
    if page=='brands':brands()
    elif page=='models':models()
    elif page=='form':form_page(data,model,features)
    elif page=='loading':loading()
    elif page=='result':result()
    else:go('brands')
    st.markdown('<div class="footer">CAR PRICE STUDIO • قیمت‌ها تضمینی نیستند</div>',unsafe_allow_html=True)
    # Render navigation after page content so no controls push the form down.
    if page != 'brands' and page != 'loading':
        if st.button('⌂ صفحه اصلی', key='nav_home', type='secondary'):
            go('brands')
        back_to = ('brands' if page == 'models' or
                   (page == 'form' and st.session_state.get('car') == 'sportage')
                   else ('models' if page == 'form' else 'form'))
        if st.button('↩ بازگشت', key='nav_back', type='secondary'):
            if back_to == 'form':
                go('form', st.session_state.get('car'))
            else:
                go(back_to)


if __name__=='__main__':main()
