import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.path import Path
import plotly.express as px
import plotly.graph_objects as go
import pydeck as pdk
import time
from streamlit.errors import StreamlitAPIException

# Set page configuration
st.set_page_config(page_title="Urban Expansion Detector", layout="wide")

# Function from paste.txt
def create_improved_cnn_diagram():
    """Create a professional CNN architecture diagram for urban expansion detection"""
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    import numpy as np
    from matplotlib.path import Path
    
    # Create figure with a dark background theme
    plt.style.use('dark_background')
    fig, ax = plt.subplots(figsize=(12, 7))
    
    # Background color
    fig.patch.set_facecolor('#1E1E1E')
    ax.set_facecolor('#1E1E1E')
    
    # Define the layer dimensions and positions
    layers = [
        {"name": "Input Layer", "details": "7*7*30\nHyperspectral Patches", "color": "#4A7BB7", "width": 0.8, "height": 0.8},
        {"name": "Conv2D", "details": "32 filters\n3*3 kernel", "color": "#71BC78", "width": 1.0, "height": 0.9},
        {"name": "Conv2D", "details": "64 filters\n3*3 kernel", "color": "#71BC78", "width": 1.2, "height": 1.0},
        {"name": "MaxPooling", "details": "2*2 window\nDropout 0.4", "color": "#FF7F50", "width": 1.0, "height": 0.8},
        {"name": "Dense", "details": "128 neurons\nBatchNorm + ReLU", "color": "#C77CFF", "width": 0.9, "height": 0.7},
        {"name": "Output", "details": "1 neuron\nSigmoid", "color": "#FFD700", "width": 0.7, "height": 0.6}
    ]
    
    # Set positions for the layers
    positions = np.linspace(0, 10, len(layers))
    
    # Draw the layers
    for i, (pos, layer) in enumerate(zip(positions, layers)):
        # Layer rectangle
        rect = patches.FancyBboxPatch(
            (pos, 2 - layer["height"]/2), 
            layer["width"], 
            layer["height"],
            boxstyle=patches.BoxStyle("Round", pad=0.1, rounding_size=0.2),
            facecolor=layer["color"],
            alpha=0.9,
            edgecolor='white',
            linewidth=1.5
        )
        ax.add_patch(rect)
        
        # Layer name
        ax.text(
            pos + layer["width"]/2, 
            2 + 0.1, 
            layer["name"],
            ha='center',
            va='center',
            fontsize=12,
            fontweight='bold',
            color='white'
        )
        
        # Layer details
        ax.text(
            pos + layer["width"]/2, 
            2 - 0.1, 
            layer["details"],
            ha='center',
            va='center',
            fontsize=10,
            color='white'
        )
        
        # Add connecting arrows (if not the last layer)
        if i < len(positions) - 1:
            next_layer = layers[i+1]
            arrow = patches.FancyArrowPatch(
                (pos + layer["width"], 2),  # Start at right of current layer
                (positions[i+1], 2),        # End at left of next layer
                connectionstyle="arc3,rad=0.1",
                arrowstyle='-|>',
                mutation_scale=15,
                lw=2,
                color='white',
                alpha=0.8
            )
            ax.add_patch(arrow)
    
    # Add feature maps visualization
    feature_map_positions = [
        {"x": positions[0] + 0.4, "y": 3.2, "size": 0.5, "color": "#4A7BB7", "alpha": 0.7},
        {"x": positions[1] + 0.5, "y": 3.3, "size": 0.5, "color": "#71BC78", "alpha": 0.7},
        {"x": positions[2] + 0.6, "y": 3.4, "size": 0.5, "color": "#71BC78", "alpha": 0.7},
        {"x": positions[3] + 0.5, "y": 3.3, "size": 0.4, "color": "#FF7F50", "alpha": 0.7},
    ]
    
    # Draw feature maps as small grids
    for fmap in feature_map_positions:
        grid_size = 3
        cell_size = fmap["size"] / grid_size
        
        for i in range(grid_size):
            for j in range(grid_size):
                cell = patches.Rectangle(
                    (fmap["x"] + i * cell_size, fmap["y"] + j * cell_size),
                    cell_size * 0.9,
                    cell_size * 0.9,
                    facecolor=fmap["color"],
                    alpha=fmap["alpha"] * np.random.uniform(0.6, 1.0),
                    edgecolor='white',
                    linewidth=0.5
                )
                ax.add_patch(cell)
    
    # Add attention visualization near the dense layer
    attention_pos = positions[4] + 0.45
    attention_grid_size = 7
    attention_cell_size = 0.05
    
    # Create a mock attention heatmap
    attention_values = np.zeros((attention_grid_size, attention_grid_size))
    for i in range(attention_grid_size):
        for j in range(attention_grid_size):
            # Create a center-focused pattern
            dist = np.sqrt((i-3)**2 + (j-3)**2)
            attention_values[i, j] = max(0, 1 - dist/4) * 0.9
    
    # Draw the attention heatmap
    for i in range(attention_grid_size):
        for j in range(attention_grid_size):
            alpha = attention_values[i, j]
            cell = patches.Rectangle(
                (attention_pos + i * attention_cell_size, 
                 3.2 + j * attention_cell_size),
                attention_cell_size * 0.9,
                attention_cell_size * 0.9,
                facecolor='#FF5722',
                alpha=alpha,
                edgecolor='none'
            )
            ax.add_patch(cell)
    
    # Add a title
    ax.text(
        5.0, 
        4.2, 
        "Dual-Stream CNN Architecture for Urban Expansion Detection",
        ha='center',
        va='center',
        fontsize=16,
        fontweight='bold',
        color='white'
    )
    
    # Add annotations for special features
    annotations = [
        {"text": "Feature\nExtraction", "x": 2.5, "y": 0.8, "color": "#71BC78"},
        {"text": "Spatial\nPooling", "x": 5.0, "y": 0.8, "color": "#FF7F50"},
        {"text": "Classification", "x": 8.0, "y": 0.8, "color": "#C77CFF"},
        {"text": "Attention\nMechanism", "x": positions[4] + 0.8, "y": 3.5, "color": "#FF5722"}
    ]
    
    for ann in annotations:
        ax.text(
            ann["x"],
            ann["y"],
            ann["text"],
            ha='center',
            va='center',
            fontsize=10,
            color=ann["color"],
            bbox=dict(facecolor='#2A2A2A', alpha=0.7, edgecolor=ann["color"], boxstyle='round,pad=0.3')
        )
    
    # Add timeline showing 2013 ? 2018
    ax.add_patch(patches.FancyArrowPatch(
        (1, 0.3), (9, 0.3),
        connectionstyle="arc3,rad=0.0",
        arrowstyle='-|>',
        mutation_scale=15,
        lw=2,
        color='#FFD700',
        alpha=0.8
    ))
    
    ax.text(2, 0.15, "2013 Data", color='#FFD700', fontsize=10, ha='center')
    ax.text(8, 0.15, "2018 Data", color='#FFD700', fontsize=10, ha='center')
    
    # Set axis limits and remove ticks
    ax.set_xlim(-0.5, 11)
    ax.set_ylim(0, 4.5)
    ax.axis('off')
    
    plt.tight_layout()
    
    return fig

# Utility functions
def generate_sample_data(year, center_lat=29.7604, center_lon=-95.3698, num_points=1000):
    """Generate sample urban expansion data points"""
    np.random.seed(42 + (year - 2013) * 10)  # Different seed for each year
    
    expansion_factor = (year - 2013) / 5  # Increases with time
    
    lats = center_lat + np.random.normal(0, 0.05, num_points)
    lons = center_lon + np.random.normal(0, 0.05, num_points)
    
    # Probability increases with time
    probs = np.random.beta(2 + expansion_factor, 5 - expansion_factor, num_points)
    
    # Create clusters
    for i in range(3):
        cluster_lat = center_lat + 0.03 * np.cos(i * 2.094)
        cluster_lon = center_lon + 0.03 * np.sin(i * 2.094)
        
        # Add higher probabilities for clusters
        mask = ((lats - cluster_lat)**2 + (lons - cluster_lon)**2 < 0.001)
        probs[mask] = 0.5 + 0.4 * expansion_factor * np.random.random(np.sum(mask))
    
    df = pd.DataFrame({
        'latitude': lats,
        'longitude': lons,
        'expansion_probability': probs,
        'is_urban': probs > (0.6 - 0.05 * expansion_factor),
        'year': year
    })
    
    return df

def create_3d_visualization_pydeck(data, threshold=0.6):
    """Create 3D pydeck visualization of urban expansion"""
    filtered_data = data[data['expansion_probability'] >= threshold].copy()
    
    # Scale elevations by probability
    filtered_data['elevation'] = filtered_data['expansion_probability'] * 500
    
    # Set colors based on probability
    filtered_data['color'] = filtered_data['expansion_probability'].apply(
        lambda p: [int(255 * p), int(165 * (1-p)), 0, 180]
    )
    
    # Create hexagon layer
    hexagon_layer = pdk.Layer(
        "HexagonLayer",
        data=filtered_data,
        get_position=["longitude", "latitude"],
        get_elevation="elevation",
        elevation_scale=1,
        extruded=True,
        radius=100,
        coverage=0.8,
        pickable=True,
        auto_highlight=True,
        colorRange=[
            [65, 182, 196],
            [127, 205, 187],
            [199, 233, 180],
            [237, 248, 177],
            [255, 255, 204],
            [255, 237, 160],
            [254, 217, 118],
            [254, 178, 76],
            [253, 141, 60],
            [252, 78, 42],
            [227, 26, 28],
            [189, 0, 38]
        ]
    )
    
    # Create scatter layer for urban points
    scatter_layer = pdk.Layer(
        "ScatterplotLayer",
        data=filtered_data[filtered_data['is_urban']],
        get_position=["longitude", "latitude"],
        get_radius=50,
        get_fill_color=[255, 0, 0, 180],
        pickable=True
    )
    
    # Create view state
    view_state = pdk.ViewState(
        latitude=filtered_data['latitude'].mean() if not filtered_data.empty else 29.7604,
        longitude=filtered_data['longitude'].mean() if not filtered_data.empty else -95.3698,
        zoom=11,
        pitch=45,
        bearing=0
    )
    
    # Create deck - use a try-except to handle empty data
    try:
        deck = pdk.Deck(
            layers=[hexagon_layer, scatter_layer],
            initial_view_state=view_state,
            map_style="mapbox://styles/mapbox/dark-v10",
            tooltip={
                "html": "<b>Expansion Probability:</b> {expansion_probability}<br><b>Year:</b> {year}",
                "style": {"backgroundColor": "steelblue", "color": "white"}
            }
        )
        return deck
    except Exception as e:
        st.error(f"Error creating 3D visualization: {e}")
        return None

def create_3d_visualization_plotly(data, threshold=0.6):
    """Create 3D visualization using Plotly (fallback if PyDeck fails)"""
    filtered_data = data[data['expansion_probability'] >= threshold].copy()
    
    # Scale height by probability
    filtered_data['height'] = filtered_data['expansion_probability'] * 0.05
    
    # Create color based on probability
    filtered_data['color'] = filtered_data['expansion_probability'].apply(
        lambda p: f'rgb({int(255*p)}, {int(165*(1-p))}, 0)'
    )
    
    # Create 3D scatter plot
    fig = px.scatter_3d(
        filtered_data,
        x='longitude',
        y='latitude',
        z='height',
        color='expansion_probability',
        color_continuous_scale='Inferno',
        size='expansion_probability',
        size_max=15,
        opacity=0.8,
        title=f'3D Urban Expansion Visualization',
        labels={
            'longitude': 'Longitude',
            'latitude': 'Latitude',
            'height': 'Expansion Intensity',
            'expansion_probability': 'Expansion Probability'
        },
        hover_data=['is_urban', 'year']
    )
    
    # Update layout
    fig.update_layout(
        height=600,
        scene=dict(
            xaxis_title='Longitude',
            yaxis_title='Latitude',
            zaxis_title='Expansion',
            aspectmode='data'
        )
    )
    
    return fig

def create_heatmap_plot(data, threshold=0.0):
    """Create plotly heatmap for urban expansion"""
    filtered_data = data[data['expansion_probability'] >= threshold].copy()
    
    # Create figure using scatter_mapbox
    fig = px.density_mapbox(
        filtered_data, 
        lat='latitude', 
        lon='longitude', 
        z='expansion_probability',
        radius=15,
        center=dict(lat=filtered_data['latitude'].mean(), lon=filtered_data['longitude'].mean()),
        zoom=9,
        mapbox_style="carto-darkmatter",
        title="Urban Expansion Heatmap",
        color_continuous_scale="Inferno",
        opacity=0.8
    )
    
    fig.update_layout(height=600)
    
    return fig

def create_urban_growth_animation(all_data, threshold=0.0):
    """Create animation of urban growth over time using plotly"""
    filtered_data = all_data[all_data['expansion_probability'] >= threshold].copy()
    
    fig = px.scatter_mapbox(
        filtered_data, 
        lat="latitude", 
        lon="longitude", 
        color="expansion_probability",
        size="expansion_probability",
        color_continuous_scale=px.colors.sequential.Inferno,
        size_max=15, 
        zoom=10,
        animation_frame="year",
        mapbox_style="carto-darkmatter",
        hover_data=["expansion_probability", "is_urban"],
        title="Urban Expansion Animation (2013-2018)",
        center=dict(lat=filtered_data['latitude'].mean(), lon=filtered_data['longitude'].mean())
    )
    
    fig.update_layout(height=600)
    
    return fig

def simulate_cnn_prediction(lat, lon, data):
    """Simulate CNN prediction for a clicked location"""
    # Find closest point in the dataset
    distances = (data['latitude'] - lat)**2 + (data['longitude'] - lon)**2
    closest_idx = distances.idxmin()
    closest_point = data.loc[closest_idx]
    
    # Create mock CNN visualization
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Mock spectral signature for 2013 and 2018
    bands = np.arange(1, 31)
    signature_2013 = 0.3 + 0.2 * np.sin(bands / 5) + 0.1 * np.random.random(30)
    signature_2018 = 0.5 + 0.3 * np.sin(bands / 5) + 0.1 * np.random.random(30)
    
    # More difference for urban expansion areas
    if closest_point['is_urban']:
        signature_2018 += 0.2
    
    # Plot spectral signatures
    ax1.plot(bands, signature_2013, 'b-', label='2013')
    ax1.plot(bands, signature_2018, 'r-', label='2018')
    ax1.set_title('Spectral Signature')
    ax1.set_xlabel('Band')
    ax1.set_ylabel('Reflectance')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # Mock attention heatmap
    attention = np.zeros((7, 7))
    for i in range(7):
        for j in range(7):
            dist = np.sqrt((i-3)**2 + (j-3)**2)
            attention[i, j] = max(0, 1 - dist/4) * closest_point['expansion_probability']
    
    im = ax2.imshow(attention, cmap='hot')
    ax2.set_title('CNN Attention Map')
    plt.colorbar(im, ax=ax2, label='Attention Weight')
    
    for i in range(7):
        for j in range(7):
            ax2.text(j, i, f"{attention[i,j]:.2f}", ha='center', va='center', 
                    color='white' if attention[i,j] > 0.5 else 'black', fontsize=8)
    
    plt.tight_layout()
    
    return fig, closest_point['expansion_probability']

def generate_yearly_comparison(all_data):
    """Generate comparison bar chart of urban expansion by year"""
    yearly_data = []
    
    for year in range(2013, 2019):
        year_data = all_data[all_data['year'] == year]
        urban_percent = 100 * year_data[year_data['is_urban']].shape[0] / year_data.shape[0]
        yearly_data.append({
            'year': year,
            'urban_percent': urban_percent
        })
    
    df = pd.DataFrame(yearly_data)
    
    fig = px.bar(
        df, 
        x='year', 
        y='urban_percent',
        title='Urban Expansion by Year',
        labels={'urban_percent': 'Urban Area (%)', 'year': 'Year'},
        color='urban_percent',
        color_continuous_scale=px.colors.sequential.Inferno
    )
    
    return fig

def create_expansion_indicator(probability, threshold):
    """Create gauge indicator for expansion probability"""
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=probability * 100,  # Convert to percentage
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': "Urban Expansion Probability (%)"},
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "darkred"},
            'bar': {'color': "darkred"},
            'steps': [
                {'range': [0, 30], 'color': "green"},
                {'range': [30, 70], 'color': "orange"},
                {'range': [70, 100], 'color': "red"}
            ],
            'threshold': {
                'line': {'color': "black", 'width': 4},
                'thickness': 0.75,
                'value': threshold * 100  # Convert to percentage
            }
        }
    ))
    
    fig.update_layout(height=250)
    
    return fig

# Main app
def main():
    st.title("??? Urban Expansion Detection Tool")
    
    # Generate sample data for all years
    all_data = pd.concat([generate_sample_data(year) for year in range(2013, 2019)])
    
    # Sidebar
    st.sidebar.header("Controls")
    
    # Year slider
    year = st.sidebar.slider("Select Year", min_value=2013, max_value=2018, value=2013, step=1)
    
    # Probability threshold slider
    threshold = st.sidebar.slider("Urban Expansion Probability Threshold", 
                                 min_value=0.0, max_value=1.0, value=0.6, step=0.05)
    
    # Add explanation of threshold
    st.sidebar.info("""
    **What is the Threshold?**
    
    The threshold is a cutoff value (between 0 and 1) that determines:
    
    - Areas with probability **above threshold** ? Classified as "Urban Expansion"
    - Areas with probability **below threshold** ? Classified as "No Change"
    
    Adjust to control sensitivity of detection.
    """)
    
    # Visualization type selector
    viz_type = st.sidebar.selectbox(
        "Visualization Type", 
        ["Heatmap", "3D Visualization", "Time Explosion Animation", "Yearly Comparison"]
    )
    
    # Filter data for current year
    year_data = all_data[all_data['year'] == year]
    
    # Info box
    expansion_percent = 100 * year_data[year_data['is_urban']].shape[0] / year_data.shape[0]
    st.sidebar.success(f"Urban areas in {year}: {expansion_percent:.1f}% of the region")
    
    # Main area with two columns
    col1, col2 = st.columns([2, 1])
    
    # Visualizations
    with col1:
        st.subheader(f"Urban Expansion ({year})")
        
        if viz_type == "Heatmap":
            fig = create_heatmap_plot(year_data, threshold)
            st.plotly_chart(fig, use_container_width=True)
            
        elif viz_type == "3D Visualization":
            # Try PyDeck first, fallback to Plotly if it fails
            try:
                deck = create_3d_visualization_pydeck(year_data, threshold)
                if deck is not None:
                    st.pydeck_chart(deck)
                else:
                    raise ValueError("PyDeck visualization failed")
            except Exception as e:
                st.warning(f"3D visualization with PyDeck failed. Using Plotly instead.")
                fig = create_3d_visualization_plotly(year_data, threshold)
                st.plotly_chart(fig, use_container_width=True)
            
        elif viz_type == "Time Explosion Animation":
            st.warning("Use the play button to animate urban growth over time")
            fig = create_urban_growth_animation(all_data, threshold)
            st.plotly_chart(fig, use_container_width=True)
            
        elif viz_type == "Yearly Comparison":
            fig = generate_yearly_comparison(all_data)
            st.plotly_chart(fig, use_container_width=True)
    
    # Handle CNN analysis
    with col2:
        st.subheader("CNN Analysis")
        
        # Select a random point or allow user input
        analysis_method = st.radio(
            "Analysis Method",
            ["Random Point", "Specific Coordinates"]
        )
        
        if analysis_method == "Random Point":
            if st.button("Analyze Random Urban Point"):
                # Use a random point from the urban areas
                urban_points = year_data[year_data['is_urban']]
                if not urban_points.empty:
                    random_idx = np.random.randint(0, len(urban_points))
                    sample_point = urban_points.iloc[random_idx]
                    lat, lon = sample_point['latitude'], sample_point['longitude']
                    
                    st.write(f"Analysis for point ({lat:.4f}, {lon:.4f})")
                    
                    # Simulate processing
                    with st.spinner("Running CNN analysis..."):
                        time.sleep(1)  # Simulate processing time
                        fig, prob = simulate_cnn_prediction(lat, lon, year_data)
                        st.pyplot(fig)
                        
                        # Display expansion probability
                        expansion_percentage = prob * 100
                        
                        # Create gauge
                        gauge_fig = create_expansion_indicator(prob, threshold)
                        st.plotly_chart(gauge_fig, use_container_width=True)
                        
                        # Classification result
                        if prob > threshold:
                            st.success(f"Classification: Urban Expansion (Confidence: {abs(prob-0.5)*2:.2f})")
                            
                            # Add explosion details for urban expansion
                            st.markdown(f"""
                            ### Urban Expansion Details
                            
                            * **Expansion Rate**: {(prob * 1.2):.2f}x faster than surrounding areas
                            * **Key Factors**: Building density, impervious surface increase
                            * **Predicted Future**: Will expand another {(prob * 30):.1f}% by 2025
                            """)
                        else:
                            st.info(f"Classification: No Change (Confidence: {abs(prob-0.5)*2:.2f})")
        else:
            # Allow user to input coordinates
            lat = st.number_input("Latitude", value=29.7604, format="%.4f")
            lon = st.number_input("Longitude", value=-95.3698, format="%.4f")
            
            if st.button("Analyze Point"):
                st.write(f"Analysis for point ({lat:.4f}, {lon:.4f})")
                
                # Simulate processing
                with st.spinner("Running CNN analysis..."):
                    time.sleep(1)  # Simulate processing time
                    fig, prob = simulate_cnn_prediction(lat, lon, year_data)
                    st.pyplot(fig)
                    
                    # Create gauge
                    gauge_fig = create_expansion_indicator(prob, threshold)
                    st.plotly_chart(gauge_fig, use_container_width=True)
                    
                    # Classification result
                    if prob > threshold:
                        st.success(f"Classification: Urban Expansion (Confidence: {abs(prob-0.5)*2:.2f})")
                        
                        # Add explosion details for urban expansion
                        st.markdown(f"""
                        ### Urban Expansion Details
                        
                        * **Expansion Rate**: {(prob * 1.2):.2f}x faster than surrounding areas
                        * **Key Factors**: Building density, impervious surface increase
                        * **Predicted Future**: Will expand another {(prob * 30):.1f}% by 2025
                        """)
                    else:
                        st.info(f"Classification: No Change (Confidence: {abs(prob-0.5)*2:.2f})")

    # Add explanation section at the bottom
    st.markdown("---")
    
    # Enhanced explanation with tabs
    st.subheader("Understanding Urban Expansion Detection")
    
    tabs = st.tabs(["CNN Architecture", "Detection Process", "Data Features", "Application"])
    
    with tabs[0]:
        col1, col2 = st.columns([2, 3])
        
        with col1:
            st.markdown("""
            ### CNN Architecture
            
            Our model uses a dual-stream CNN architecture to process hyperspectral data:
            
            1. **Input Layer**: 7*7 patches with 30 spectral bands
            2. **Convolutional Blocks**: Extract spatial and spectral features
            3. **Feature Fusion**: Combines information from both years
            4. **Dense Layers**: Perform classification based on detected changes
            5. **Output**: Urban expansion probability (0-1)
            
            The model includes attention mechanisms to focus on the most significant changes.
            """)
            
        with col2:
            # Use the improved CNN architecture diagram here
            fig = create_improved_cnn_diagram()
            st.pyplot(fig)
    
    with tabs[1]:
        st.markdown("""
        ### Urban Expansion Detection Process
        
        1. **Data Collection**: Hyperspectral imagery from 2013 and 2018
        2. **Preprocessing**: Normalization, band selection, and patch extraction
        3. **Feature Extraction**: CNN processes spatial and spectral features
        4. **Change Detection**: Compare features between time periods
        5. **Classification**: Areas classified based on probability threshold
        6. **Validation**: Results compared with ground truth data
        
        The process highlights areas where non-urban land has transformed into urban development between 2013 and 2018.
        """)
        
        # Add a simple process flow diagram
        process_steps = ["Data\nCollection", "Preprocessing", "Feature\nExtraction", "Change\nDetection", "Classification", "Validation"]
        fig, ax = plt.subplots(figsize=(10, 2))
        
        for i, step in enumerate(process_steps):
            ax.add_patch(plt.Rectangle((i, 0), 0.8, 0.8, color=plt.cm.viridis(i/len(process_steps)), alpha=0.8))
            ax.text(i+0.4, 0.4, step, ha='center', va='center', fontweight='bold')
            
            if i < len(process_steps) - 1:
                ax.arrow(i+0.8, 0.4, 0.2, 0, head_width=0.1, head_length=0.05, fc='black', ec='black')
        
        ax.set_xlim(-0.2, len(process_steps))
        ax.set_ylim(-0.2, 1)
        ax.axis('off')
        st.pyplot(fig)
        
    with tabs[2]:
        st.markdown("""
        ### Key Data Features
        
        The model analyzes multiple features to detect urban expansion:
        
        | Feature Type | Description | Importance |
        |--------------|-------------|------------|
        | Spectral Signature | Reflectance patterns across bands | High |
        | Texture | Spatial patterns and roughness | Medium |
        | NDVI | Normalized Difference Vegetation Index | High |
        | NDBI | Normalized Difference Built-up Index | High |
        | Temporal Change | Difference between years | Very High |
        
        Urban areas typically show increases in impervious surfaces, higher reflectance in certain bands, and decreased vegetation indices.
        """)
        
    with tabs[3]:
        st.markdown("""
        ### Applications of Urban Expansion Detection
        
        Accurate detection of urban expansion has numerous applications:
        
        - **Urban Planning**: Guide development and infrastructure investments
        - **Environmental Monitoring**: Track habitat loss and land use changes
        - **Resource Management**: Plan for water, energy, and transportation needs
        - **Climate Studies**: Understand urban heat island effects and carbon emissions
        - **Policy Development**: Support evidence-based urban growth policies
        
        This technology helps create more sustainable, resilient cities through better understanding of urban growth patterns.
        """)

if __name__ == "__main__":
    main()
