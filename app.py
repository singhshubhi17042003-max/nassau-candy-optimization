import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor

# Page Configuration
st.set_page_config(page_title="Nassau Candy Optimization System", page_icon="🍫", layout="wide")

# Data Load aur Live Model Training (No .pkl version mismatch!)
@st.cache_data
def load_data():
    df = pd.read_csv("cleaned_nassau_data.csv")
    sim_df = pd.read_csv("simulation_results.csv")
    rec_df = pd.read_csv("top_recommendations.csv")
    return df, sim_df, rec_df

@st.cache_resource
def train_live_model(df):
    features = ['Product Name', 'Current_Factory', 'Region', 'Ship Mode', 'Units', 'Shipping_Distance_KM']
    X = df[features]
    y = df['Lead_Time_Days']
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), ['Units', 'Shipping_Distance_KM']),
            ('cat', OneHotEncoder(handle_unknown='ignore'), ['Product Name', 'Current_Factory', 'Region', 'Ship Mode'])
        ]
    )
    X_processed = preprocessor.fit_transform(X)
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_processed, y)
    return model, preprocessor

df, sim_df, rec_df = load_data()
model, preprocessor = train_live_model(df)

factory_coords = {
    "Lot's O' Nuts": (32.881893, -111.768036),
    "Wicked Choccy's": (32.076176, -81.088371),
    "Sugar Shack": (48.119140, -96.181150),
    "Secret Factory": (41.446333, -90.565487),
    "The Other Factory": (35.117500, -89.971107)
}

def haversine_distance(lat1, lon1, lat2, lon2):
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2.0)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2.0)**2
    return R * (2 * np.arcsin(np.sqrt(a)))

# --- SIDEBAR FILTERS ---
st.sidebar.title("🎛️ Control Panel")
selected_product = st.sidebar.selectbox("1. Select Product", df['Product Name'].unique())
selected_region = st.sidebar.selectbox("2. Select Region", ["All Regions"] + list(df['Region'].unique()))
selected_ship_mode = st.sidebar.selectbox("3. Select Ship Mode", ["All Modes"] + list(df['Ship Mode'].unique()))

st.sidebar.markdown("---")
st.sidebar.subheader("⚖️ Optimization Priority")
speed_weight = st.sidebar.slider("Speed Priority vs Profit Priority", 0, 100, 60, help="0 = Only Profit, 100 = Only Speed")
profit_weight = 100 - speed_weight
st.sidebar.caption(f"Current Balance: **{speed_weight}% Speed** | **{profit_weight}% Profit**")

# --- MAIN HEADER ---
st.title("🍫 Nassau Candy Distributor: Factory Reallocation System")
st.markdown("AI-Powered Decision Intelligence for Shipping Lead Time Reduction & Margin Protection")

# Data Filtering
filtered_df = df[df['Product Name'] == selected_product].copy()
if selected_region != "All Regions":
    filtered_df = filtered_df[filtered_df['Region'] == selected_region]
if selected_ship_mode != "All Modes":
    filtered_df = filtered_df[filtered_df['Ship Mode'] == selected_ship_mode]

if len(filtered_df) == 0:
    st.warning("⚠️ Is filter combination ke liye koi order nahi mila. Kripya Region ya Ship Mode 'All' rakhein.")
    st.stop()

# Live Simulation Calculation
curr_factory = filtered_df['Current_Factory'].iloc[0]
curr_lead_time = filtered_df['Lead_Time_Days'].mean()
curr_dist = filtered_df['Shipping_Distance_KM'].mean()
avg_profit = filtered_df['Gross Profit'].mean()
avg_cost = filtered_df['Cost'].mean()

live_sim = []
for f_name, (f_lat, f_lon) in factory_coords.items():
    temp_df = filtered_df.copy()
    temp_df['Current_Factory'] = f_name
    temp_df['Shipping_Distance_KM'] = haversine_distance(f_lat, f_lon, temp_df['Cust_Lat'], temp_df['Cust_Lon'])
    
    X_in = preprocessor.transform(temp_df[['Product Name', 'Current_Factory', 'Region', 'Ship Mode', 'Units', 'Shipping_Distance_KM']])
    pred_lt = model.predict(X_in).mean()
    new_dist = temp_df['Shipping_Distance_KM'].mean()
    
    lt_red = ((curr_lead_time - pred_lt) / curr_lead_time) * 100
    cost_impact = ((new_dist - curr_dist) / 1000.0) * (0.02 * avg_cost)
    new_prof = avg_profit - cost_impact
    prof_chg = ((new_prof - avg_profit) / avg_profit) * 100
    
    opt_score = (speed_weight/100 * lt_red) + (profit_weight/100 * prof_chg)
    
    live_sim.append({
        "Factory": f_name,
        "Predicted Lead Time (Days)": round(pred_lt, 2),
        "Lead Time Reduction (%)": round(lt_red, 2),
        "Avg Distance (KM)": round(new_dist, 1),
        "Profit Change (%)": round(prof_chg, 2),
        "Optimization Score": round(opt_score, 2)
    })

live_sim_df = pd.DataFrame(live_sim).sort_values(by="Optimization Score", ascending=False)
best_factory_row = live_sim_df.iloc[0]

# --- TOP KPI METRICS ---
col1, col2, col3, col4 = st.columns(4)
col1.metric("Current Factory", curr_factory)
col2.metric("Recommended Factory", best_factory_row['Factory'], delta="Optimal Choice")
col3.metric("Lead Time Reduction", f"{best_factory_row['Lead Time Reduction (%)']}%", delta=f"{round(curr_lead_time - best_factory_row['Predicted Lead Time (Days)'], 1)} Days Saved")
col4.metric("Profit Impact", f"{best_factory_row['Profit Change (%)']}%", delta="Margin Stability")

st.markdown("---")

# --- TABS FOR 4 REQUIRED MODULES ---
tab1, tab2, tab3, tab4 = st.tabs([
    "🏭 1. Factory Simulator", 
    "📊 2. What-If Analysis", 
    "🏆 3. Top Recommendations", 
    "⚠️ 4. Risk & Impact Panel"
])

with tab1:
    st.subheader(f"Predicted Performance Across All 5 Factories for '{selected_product}'")
    st.dataframe(live_sim_df, use_container_width=True)

with tab2:
    st.subheader("Current vs Recommended Factory Comparison")
    fig = go.Figure(data=[
        go.Bar(name='Current Factory (' + curr_factory + ')', x=['Lead Time (Days)'], y=[curr_lead_time], marker_color='#EF553B'),
        go.Bar(name='Recommended (' + best_factory_row['Factory'] + ')', x=['Lead Time (Days)'], y=[best_factory_row['Predicted Lead Time (Days)']], marker_color='#00CC96')
    ])
    fig.update_layout(barmode='group', height=400, title="Average Shipping Lead Time Comparison")
    st.plotly_chart(fig, use_container_width=True)

with tab3:
    st.subheader("Company-Wide Top Reassignment Recommendations")
    st.dataframe(rec_df[['Product Name', 'Current Factory', 'Simulated Factory', 'Lead Time Reduction (%)', 'Profit Change (%)']], use_container_width=True)

with tab4:
    st.subheader("Risk & Profit Sensitivity Alerts")
    risky_moves = sim_df[sim_df['Risk Status'] != "Safe & Optimal"]
    st.error(f"🚨 Total {len(risky_moves)} factory reallocation scenarios flagged as High Risk or Inefficient.")
    st.dataframe(risky_moves[['Product Name', 'Current Factory', 'Simulated Factory', 'Lead Time Reduction (%)', 'Profit Change (%)', 'Risk Status']], use_container_width=True)
