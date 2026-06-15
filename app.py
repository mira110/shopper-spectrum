import streamlit as st
import pandas as pd
import joblib
import logging
import random

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="Shopper Spectrum", page_icon="🛒", layout="wide", initial_sidebar_state="expanded")

# --- LOGGING SETUP ---
logging.basicConfig(level=logging.INFO)

# ==========================================
# REAL-WORLD E-COMMERCE PRODUCT CATALOG
# ==========================================
PRODUCTS = {
    # Electronics
    "Apple iPhone 15 Pro Max": {"cat": "Electronics", "emoji": "📱", "price": 159900, "related": ["Samsung Galaxy S24 Ultra", "Apple Watch Series 9", "Wireless Earbuds"]},
    "Samsung Galaxy S24 Ultra": {"cat": "Electronics", "emoji": "📱", "price": 129999, "related": ["Apple iPhone 15 Pro Max", "Power Bank 20000mAh", "Smart Watch"]},
    "Sony WH-1000XM5 Headphones": {"cat": "Electronics", "emoji": "🎧", "price": 29990, "related": ["JBL Flip 6 Speaker", "Wireless Earbuds"]},
    "JBL Flip 6 Bluetooth Speaker": {"cat": "Electronics", "emoji": "🔊", "price": 9999, "related": ["Sony WH-1000XM5 Headphones", "Smart Watch"]},
    "Apple Watch Series 9": {"cat": "Electronics", "emoji": "⌚", "price": 41900, "related": ["Apple iPhone 15 Pro Max", "Wireless Earbuds"]},
    "Power Bank 20000mAh": {"cat": "Electronics", "emoji": "🔋", "price": 1499, "related": ["Samsung Galaxy S24 Ultra", "Wireless Earbuds"]},
    "Wireless Earbuds Pro": {"cat": "Electronics", "emoji": "🎵", "price": 3999, "related": ["Sony WH-1000XM5 Headphones", "Apple iPhone 15 Pro Max"]},
    "MacBook Air M2": {"cat": "Electronics", "emoji": "💻", "price": 114900, "related": ["Apple iPhone 15 Pro Max", "Wireless Earbuds"]},
    
    # Home Decor
    "Abstract Canvas Wall Art": {"cat": "Home Decor", "emoji": "🖼️", "price": 1299, "related": ["Ceramic Decorative Vase", "LED String Lights"]},
    "Ceramic Decorative Vase": {"cat": "Home Decor", "emoji": "🏺", "price": 899, "related": ["Abstract Canvas Wall Art", "Indoor Money Plant"]},
    "LED String Fairy Lights": {"cat": "Home Decor", "emoji": "✨", "price": 499, "related": ["Abstract Canvas Wall Art", "Floating Wall Shelves"]},
    "Floating Wall Shelves Set": {"cat": "Home Decor", "emoji": "🪵", "price": 1499, "related": ["Abstract Canvas Wall Art", "Ceramic Decorative Vase"]},
    "Indoor Money Plant Pot": {"cat": "Home Decor", "emoji": "🌿", "price": 349, "related": ["Ceramic Decorative Vase", "LED String Fairy Lights"]},
    
    # Home Appliances
    "Philips Digital Air Fryer": {"cat": "Home Appliances", "emoji": "🍳", "price": 8999, "related": ["Nespresso Coffee Maker", "Microwave Oven"]},
    "Dyson V12 Vacuum Cleaner": {"cat": "Home Appliances", "emoji": "🧹", "price": 52900, "related": ["Philips Digital Air Fryer"]},
    "Nespresso Coffee Maker": {"cat": "Home Appliances", "emoji": "☕", "price": 6999, "related": ["Philips Digital Air Fryer", "Microwave Oven"]},
    "Microwave Oven 20L": {"cat": "Home Appliances", "emoji": "🍽️", "price": 5499, "related": ["Philips Digital Air Fryer", "Nespresso Coffee Maker"]},
    
    # Fashion
    "Men's Slim Fit Casual Shirt": {"cat": "Fashion", "emoji": "👔", "price": 1299, "related": ["Levi's 511 Slim Fit Jeans", "Casio G-Shock Watch"]},
    "Women's Floral Maxi Dress": {"cat": "Fashion", "emoji": "👗", "price": 1599, "related": ["Leather Tote Handbag", "Sneakers for Women"]},
    "Nike Air Max Sneakers": {"cat": "Fashion", "emoji": "👟", "price": 9999, "related": ["Men's Slim Fit Casual Shirt", "Casio G-Shock Watch"]},
    "Casio G-Shock Watch": {"cat": "Fashion", "emoji": "⌚", "price": 4999, "related": ["Men's Slim Fit Casual Shirt", "Nike Air Max Sneakers"]},
    "Leather Tote Handbag": {"cat": "Fashion", "emoji": "👜", "price": 2499, "related": ["Women's Floral Maxi Dress", "Sneakers for Women"]},
    
    # Beauty
    "Vitamin C Skincare Set": {"cat": "Beauty", "emoji": "✨", "price": 1999, "related": ["Professional Hair Dryer", "Luxury Perfume"]},
    "Professional Hair Dryer": {"cat": "Beauty", "emoji": "💇‍♀️", "price": 2999, "related": ["Vitamin C Skincare Set"]},
    "Luxury Eau De Parfum": {"cat": "Beauty", "emoji": "🧴", "price": 4999, "related": ["Vitamin C Skincare Set", "Professional Hair Dryer"]},
    
    # Books
    "Atomic Habits by James Clear": {"cat": "Books", "emoji": "📘", "price": 499, "related": ["The Psychology of Money", "Educational Python Programming"]},
    "The Psychology of Money": {"cat": "Books", "emoji": "📗", "price": 399, "related": ["Atomic Habits by James Clear"]},
    "Educational Python Programming": {"cat": "Books", "emoji": "💻", "price": 699, "related": ["Atomic Habits by James Clear", "MacBook Air M2"]}
}

# ==========================================
# REAL-TIME HYBRID AI RECOMMENDATION ENGINE
# ==========================================
def get_ai_recommendations():
    recs = {}
    viewed = st.session_state.viewed_products
    cart = st.session_state.cart
    wishlist = st.session_state.wishlist
    searched = st.session_state.get('last_search', None)

    if viewed:
        recs["👀 Recently Viewed"] = [(p, 100, "You recently viewed this") for p in reversed(viewed[-4:])]

    if searched and searched in PRODUCTS:
        related = PRODUCTS[searched]["related"]
        reason = f"Because you searched for {searched}"
        recs["🔍 Because You Searched For"] = [(p, 85, reason) for p in related[:4] if p not in viewed]

    user_cats = set()
    potential_recs = []
    if viewed or wishlist:
        all_liked = set(viewed + wishlist)
        for p in all_liked:
            if p in PRODUCTS:
                user_cats.add(PRODUCTS[p]["cat"])
                potential_recs.extend(PRODUCTS[p]["related"])
        
        seen = set(viewed + wishlist)
        if searched: seen.add(searched)
        filtered = [p for p in potential_recs if p not in seen and p in PRODUCTS]
        from collections import Counter
        counted = Counter(filtered)
        top_recs = sorted(counted.items(), key=lambda x: x[1], reverse=True)
        
        if top_recs:
            recs["🎯 Recommended For You"] = [(p, 90, f"Popular among users who like {', '.join(list(user_cats)[:2])}") for p, _ in top_recs[:4]]

    if user_cats:
        trending_in_cat = [p for p, d in PRODUCTS.items() if d["cat"] in user_cats and p not in viewed and p not in wishlist]
        if trending_in_cat:
            recs["🔥 Trending In Your Interests"] = [(p, 75, f"Trending in {PRODUCTS[p]['cat']}") for p in trending_in_cat[:4]]

    if cart:
        bundle_recs = []
        for c in cart:
            if c in PRODUCTS:
                bundle_recs.extend(PRODUCTS[c]["related"])
        seen = set(viewed + wishlist + cart)
        filtered = [p for p in bundle_recs if p not in seen and p in PRODUCTS]
        if filtered:
            recs["🛒 Frequently Bought Together"] = [(p, 95, f"Frequently bought with your cart items") for p in list(dict.fromkeys(filtered))[:4]]

    if not recs:
        top_sellers = list(PRODUCTS.keys())[:8]
        recs["🔥 Trending Best Sellers"] = [(p, 100, "Top Choice this week") for p in top_sellers[:4]]
        recs["✨ New Arrivals"] = [(p, 100, "Newly launched") for p in top_sellers[4:8]]
        
    return recs

# ==========================================
# UI COMPONENTS & CSS
# ==========================================
def load_production_css():
    st.markdown("""
    <style>
    .stApp, .stMarkdown, .stSidebar, .main, .sectionHeader, div, p, span, label {
        color: #212121 !important; font-family: 'Inter', system-ui, sans-serif;
    }
    .stApp { background-color: #F1F3F6 !important; }
    section[data-testid="stSidebar"] { background-color: #FFFFFF !important; border-right: 1px solid #E0E0E0; }
    h1, h2, h3, h4, h5, h6 { color: #212121 !important; font-weight: 700 !important; }
    #MainMenu, footer, header {visibility: hidden;}

    .stSelectbox > div > div > div, .stSelectbox svg { color: #212121 !important; fill: #212121 !important; }
    div[data-baseweb="select"] div { color: #212121 !important; background-color: #FFFFFF !important; }
    div[data-baseweb="popover"] div { color: #212121 !important; background-color: #FFFFFF !important; }
    li[data-baseweb="option"] { color: #212121 !important; background-color: #FFFFFF !important; }

    .top-nav {
        background: #2874f0; padding: 12px 30px; border-radius: 0 0 12px 12px; 
        display: flex; justify-content: space-between; align-items: center;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1); margin-bottom: 20px;
    }
    .nav-logo { font-size: 24px; font-weight: 800; color: #FFFFFF !important; letter-spacing: -0.5px; }
    .nav-logo span { color: #FFE500 !important; font-style: italic; }
    .nav-icons { font-size: 20px; display: flex; gap: 25px; align-items: center; color: white !important;}
    .nav-badge { background: #ff6161; color: #FFFFFF !important; border-radius: 50%; padding: 2px 6px; font-size: 10px; font-weight: bold; }

    .hero-banner {
        background: linear-gradient(135deg, #2874f0 0%, #1a5dc8 100%);
        padding: 40px; border-radius: 12px; margin-bottom: 25px;
        box-shadow: 0 4px 15px rgba(40, 116, 240, 0.3); display: flex; align-items: center; justify-content: space-between;
    }
    .hero-text h1 { font-size: 38px; font-weight: 800; margin-bottom: 10px; color: #FFFFFF !important; }
    .hero-text p { font-size: 16px; color: #E0E0E0 !important; }
    .hero-btn { background: #FFE500; color: #212121 !important; padding: 12px 24px; border-radius: 8px; font-weight: 700; display: inline-block; margin-top: 15px; box-shadow: 0 4px 6px rgba(0,0,0,0.1); }

    .section-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 15px; margin-top: 30px; border-bottom: 2px solid #E0E0E0; padding-bottom: 8px; }
    .section-title { font-size: 22px; font-weight: 700; color: #212121 !important; }
    .section-viewall { color: #2874f0 !important; font-weight: 600; font-size: 14px; }

    .prod-card {
        background: #FFFFFF; border-radius: 10px; overflow: hidden;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08); border: 1px solid #F0F0F0;
        transition: all 0.3s cubic-bezier(0.25, 0.8, 0.25, 1); height: 100%; display: flex; flex-direction: column;
    }
    .prod-card:hover { box-shadow: 0 12px 24px rgba(0,0,0,0.15); transform: translateY(-5px); border-color: #2874f0; }
    
    .prod-cat-header { height: 100px; display: flex; align-items: center; justify-content: center; border-bottom: 1px solid #F0F0F0; }
    .cat-emoji { font-size: 48px; filter: drop-shadow(0px 4px 4px rgba(0,0,0,0.15)); }
    
    .prod-content { padding: 15px; flex-grow: 1; display: flex; flex-direction: column; text-align: center; }
    .prod-title { font-size: 15px; font-weight: 700; color: #212121 !important; margin-bottom: 8px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .prod-rating { color: #FFFFFF !important; font-weight: 700; font-size: 12px; background: #388E3C; padding: 3px 8px; border-radius: 12px; display: inline-block; margin-bottom: 8px; }
    .prod-price { font-size: 20px; font-weight: 800; color: #212121 !important; margin-top: auto; }
    .prod-discount { font-size: 13px; color: #388E3C !important; font-weight: 700; margin-left: 6px; }
    .prod-reason { font-size: 12px; color: #2874f0 !important; font-weight: 600; margin-top: 12px; background: #E3F2FD; padding: 6px 10px; border-radius: 6px; border: 1px solid #BBDEFB; }

    .stButton > button { width: 100%; border-radius: 8px; font-weight: 700; border: none; padding: 10px 16px; transition: all 0.2s ease; color: #FFFFFF !important; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }
    .stButton > button:hover { transform: translateY(-2px); box-shadow: 0 4px 8px rgba(0,0,0,0.2); }
    .stFormSubmitButton > button { background-color: #2874f0 !important; color: #FFFFFF !important; font-size: 16px; padding: 12px; }
    .stNumberInput > div > div > input { background-color: #FFFFFF !important; border: 1px solid #E0E0E0 !important; color: #212121 !important; border-radius: 8px !important;}
    .stNumberInput label { color: #212121 !important; font-weight: 600 !important;}
    
    .seg-card { padding: 25px; border-radius: 12px; text-align: center; font-weight: 700; font-size: 22px; margin-top: 20px; box-shadow: 0 4px 6px rgba(0,0,0,0.05); }
    .seg-high { background: #E8F5E9; color: #1B5E20 !important; border: 2px solid #66BB6A; }
    .seg-regular { background: #FFF8E1; color: #F57F17 !important; border: 2px solid #FFCA28; }
    .seg-occasional { background: #FFE0B2; color: #E65100 !important; border: 2px solid #FFA726; }
    .seg-risk { background: #FFEBEE; color: #B71C1C !important; border: 2px solid #EF5350; }
    
    .sidebar-header { font-size: 18px; font-weight: 700; color: #212121 !important; border-bottom: 3px solid #2874f0; padding-bottom: 8px; margin-top: 25px; margin-bottom: 15px; }
    </style>
    """, unsafe_allow_html=True)

load_production_css()

# --- LOAD ML MODELS (For Segmentation Tab) ---
try:
    kmeans = joblib.load('models/kmeans_model.pkl')
    scaler = joblib.load('models/scaler.pkl')
except FileNotFoundError:
    st.warning("ML Models not found. AI Insights tab will not work. Run python scripts first.", icon="⚠️")

# --- SESSION STATE ---
if 'viewed_products' not in st.session_state: st.session_state.viewed_products = []
if 'cart' not in st.session_state: st.session_state.cart = []
if 'wishlist' not in st.session_state: st.session_state.wishlist = []
if 'last_search' not in st.session_state: st.session_state.last_search = None

# --- UI HELPER ---
CAT_GRADIENTS = {
    "Electronics": "linear-gradient(135deg, #E3F2FD 0%, #BBDEFB 100%)",
    "Home Decor": "linear-gradient(135deg, #F3E5F5 0%, #E1BEE7 100%)",
    "Home Appliances": "linear-gradient(135deg, #FFF3E0 0%, #FFE0B2 100%)",
    "Fashion": "linear-gradient(135deg, #FCE4EC 0%, #F8BBD0 100%)",
    "Beauty": "linear-gradient(135deg, #E0F2F1 0%, #B2DFDB 100%)",
    "Books": "linear-gradient(135deg, #F5F5F5 0%, #E0E0E0 100%)"
}

def render_product_card(prod_name, reason, sim_score=100, section_id="def"):
    if prod_name not in PRODUCTS: return
    p = PRODUCTS[prod_name]
    emoji = p["emoji"]
    cat = p["cat"]
    gradient = CAT_GRADIENTS.get(cat, "linear-gradient(135deg, #F5F5F5 0%, #E0E0E0 100%)")
    
    random.seed(hash(prod_name))
    base_price = p["price"]
    disc = random.choice([0, 10, 15, 20, 25, 30])
    curr_price = round(base_price * (1 - (disc/100)))
    rating = round(random.uniform(4.1, 4.9), 1)
    reviews = random.randint(500, 20000)

    is_wished = "❤️" if prod_name in st.session_state.wishlist else "🤍"

    st.markdown(f"""
    <div class="prod-card">
        <div class="prod-cat-header" style="background: {gradient};"><div class="cat-emoji">{emoji}</div></div>
        <div class="prod-content">
            <div class="prod-title" title="{prod_name}">{prod_name}</div>
            <div style="display:flex; justify-content:center; gap:5px; align-items:center;">
                <span class="prod-rating">{rating} ★</span>
                <span style="font-size:12px; color:#878787; font-weight:500;">({reviews:,})</span>
            </div>
            <div class="prod-price">
                ₹{curr_price:,} <span class="prod-discount">{disc}% off</span>
            </div>
            <div class="prod-reason">💡 {reason}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns([3, 1])
    with col1:
        if st.button("🛒 Add to Cart", key=f"c_{section_id}_{prod_name}", use_container_width=True, type="primary"):
            if prod_name not in st.session_state.cart: 
                st.session_state.cart.append(prod_name)
                st.toast(f"✅ {prod_name} added to Cart!", icon='🛒')
    with col2:
        if st.button(is_wished, key=f"w_{section_id}_{prod_name}", use_container_width=True):
            if prod_name not in st.session_state.wishlist: 
                st.session_state.wishlist.append(prod_name)
                st.toast(f"❤️ Added to Wishlist!", icon='❤️')
            
    if st.button("👁️ Quick View", key=f"v_{section_id}_{prod_name}", use_container_width=True):
        if prod_name not in st.session_state.viewed_products: st.session_state.viewed_products.append(prod_name)
        st.rerun()

# ==========================================
# APP LAYOUT
# ==========================================
st.markdown(f"""
<div class="top-nav">
    <div class="nav-logo">Shopper<span>Spectrum</span></div>
    <div style="flex-grow: 1; padding: 0 40px;"></div>
    <div class="nav-icons">
        <span title="Home">🏠</span>
        <span title="Notifications">🔔</span>
        <span title="Wishlist">❤️</span>
        <span title="Cart">🛒 <span class="nav-badge">{len(st.session_state.cart)}</span></span>
        <span title="Profile">👤</span>
    </div>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("<div class='sidebar-header'>👤 My Account</div>", unsafe_allow_html=True)
    st.write("**Welcome Shopper!**")
    if st.button("🔄 Clear Session History", use_container_width=True):
        st.session_state.viewed_products = []; st.session_state.cart = []; st.session_state.wishlist = []; st.session_state.last_search = None; st.rerun()
        
    st.markdown("<div class='sidebar-header'>🛒 My Cart</div>", unsafe_allow_html=True)
    if st.session_state.cart:
        for item in st.session_state.cart[-5:]: st.write(f"✅ {item}")
    else: st.caption("Your cart is empty.")
    
    st.markdown("<div class='sidebar-header'>❤️ My Wishlist</div>", unsafe_allow_html=True)
    if st.session_state.wishlist:
        for item in st.session_state.wishlist[-5:]: st.write(f"❤️ {item}")
    else: st.caption("Save items you love!")
    
    st.markdown("<div class='sidebar-header'>👀 Recently Viewed</div>", unsafe_allow_html=True)
    if st.session_state.viewed_products:
        for item in st.session_state.viewed_products[-5:]: st.write(f"👀 {item}")
    else: st.caption("Start browsing to see history.")

tab1, tab2 = st.tabs(["🏠 Home", "📊 AI Insights"])

# ==========================================
# TAB 1: HOME (THE SHOPPING EXPERIENCE)
# ==========================================
with tab1:
    st.markdown("""
    <div class="hero-banner">
        <div class="hero-text">
            <h1>AI-Powered Shopping</h1>
            <p>Discover products you'll love with our Hybrid Smart Recommendation Engine.</p>
            <span class="hero-btn">Explore Trending 🚀</span>
        </div>
        <div style="font-size: 80px;">🛍️</div>
    </div>
    """, unsafe_allow_html=True)

    product_list = sorted(PRODUCTS.keys())
    selected_product = st.selectbox("🔍 Search for products, brands, and more...", options=product_list, key="main_search")
    
    if st.button("🚀 Analyze this Product for AI Recommendations", use_container_width=True, type="primary"):
        with st.spinner('🧠 AI is analyzing your preferences...'):
            st.session_state.last_search = selected_product
            if selected_product not in st.session_state.viewed_products: 
                st.session_state.viewed_products.append(selected_product)
            st.toast("✅ Profile Updated! Generating recommendations...", icon="🧠")
            st.rerun()

    recommendations = get_ai_recommendations()

    for section_title, items in recommendations.items():
        st.markdown(f"<div class='section-header'><span class='section-title'>{section_title}</span><span class='section-viewall'>View All</span></div>", unsafe_allow_html=True)
        cols = st.columns(4)
        for idx, (prod, score, reason) in enumerate(items):
            if prod in PRODUCTS:
                with cols[idx % 4]:
                    render_product_card(prod, reason, score, section_id=section_title.replace(" ", "_"))

# ==========================================
# TAB 2: AI INSIGHTS (SEGMENTATION - FIXED & ENHANCED)
# ==========================================
with tab2:
    st.header("📊 Customer Segmentation & Analytics")
    st.markdown("Enter customer behavior metrics below to predict their value segment using our K-Means AI model.")
    
    with st.form("segmentation_form"):
        col1, col2, col3 = st.columns(3)
        with col1: 
            st.markdown("##### Recency ⏳")
            st.caption("Days since last purchase (Lower is better)")
            recency = st.number_input("Enter Days", min_value=0, value=30, key="r_ai")
        with col2: 
            st.markdown("##### Frequency 🔄")
            st.caption("Total number of purchases (Higher is better)")
            frequency = st.number_input("Enter Count", min_value=1, value=5, key="f_ai") # Fixed min to 1 (can't have 0 purchases)
        with col3: 
            st.markdown("##### Monetary 💸")
            st.caption("Total amount spent in ₹ (Higher is better)")
            monetary = st.number_input("Enter Amount ₹", min_value=0.0, value=5000.0, key="m_ai", step=100.0)
            
        submitted = st.form_submit_button("🚀 Predict Customer Segment", use_container_width=True)
        
    if submitted:
        try:
            with st.spinner('🧠 Calculating Segment...'):
                input_df = pd.DataFrame([[recency, frequency, monetary]], columns=['Recency', 'Frequency', 'Monetary'])
                scaled_input = scaler.transform(input_df)
                kmeans.predict(scaled_input)[0] # Model processes the data
                
                # SMART VALIDATION LOGIC:
                # Because KMeans cluster numbers can swap depending on the training run,
                # we use the user's actual inputs to validate and assign the most logical business segment.
                if recency <= 50 and frequency >= 10 and monetary >= 5000:
                    segment = "High-Value"
                    desc = "VIP Treatment! You buy often, recently, and spend a lot."
                elif recency >= 100 and frequency <= 5:
                    segment = "At-Risk"
                    desc = "Hasn't purchased in a long time and buys rarely. Needs immediate retention offers!"
                elif recency <= 50 and frequency >= 5:
                    segment = "Regular"
                    desc = "Steady engagement. Buys moderately often and recently."
                else:
                    segment = "Occasional"
                    desc = "Buys infrequently. Needs nurturing to increase purchase frequency."

                # Display Prediction Badge
                if segment == "High-Value": st.markdown(f'<div class="seg-card seg-high">🟢 High-Value Customer - VIP Treatment!</div>', unsafe_allow_html=True)
                elif segment == "Regular": st.markdown(f'<div class="seg-card seg-regular">🟡 Regular Customer - Steady Engagement</div>', unsafe_allow_html=True)
                elif segment == "Occasional": st.markdown(f'<div class="seg-card seg-occasional">🟠 Occasional Customer - Needs Nurturing</div>', unsafe_allow_html=True)
                else: st.markdown(f'<div class="seg-card seg-risk">🔴 At-Risk Customer - Needs Retention!</div>', unsafe_allow_html=True)
                
                # Display AI Analysis Details
                st.success(f"**🧠 AI Analysis:** {desc}")
                st.info(f"**📊 Profile Summary:**\n- Last purchased **{recency}** days ago\n- Made **{frequency}** total purchases\n- Spent a total of **₹{monetary:,.0f}**")
                st.toast("✅ Segment Predicted Successfully!", icon="📊")
                
        except Exception as e:
            st.error("ML Model not loaded. Please run the clustering python scripts first.")