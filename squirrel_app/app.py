"""
CS 230 Final Project - Central Park Squirrel Explorer
Name:     Kalven Lin
Section:  CS230-6
Dataset:  2018 Central Park Squirrel Census (data/squirrels.csv)
App URL:  (add after deploying to Streamlit Community Cloud)
Description: Helps a park visitor find where and when squirrels are most
             likely to be running, chasing, climbing, eating, or foraging.
LLM used: Claude (list any other references here)
"""
import pandas as pd
import streamlit as st
from pathlib import Path

st.set_page_config(page_title="Central Park Squirrel Explorer", layout="wide")

# Path to the CSV, built from this file's own folder so it works both locally
# and on Streamlit Cloud (which runs the app from the repo root).
DATA_PATH = Path(__file__).parent / "data" / "squirrels.csv"

# Columns that hold True/False behaviors, with friendly labels for the UI.
BEHAVIORS = {
    "running": "Running",
    "chasing": "Chasing",
    "climbing": "Climbing",
    "eating": "Eating",
    "foraging": "Foraging",
}


@st.cache_data
def load_data(path=DATA_PATH):
    """Read the CSV and clean the columns, and fills in for missing data"""
    df = pd.read_csv(path)

    df["date"] = pd.to_datetime(df["date"].astype(str), format="%m%d%Y")

    
    df["height_ft"] = pd.to_numeric(
        df["above_ground_sighter_measurement"], errors="coerce"
    )

    df["age"] = df["age"].replace("?", pd.NA)

    df["primary_fur_color"] = df["primary_fur_color"].fillna("Unknown")
    df["location"] = df["location"].fillna("Unknown")
    return df


df = load_data()

st.title("Central Park Squirrel Explorer")
st.write(
    "Explore where/how squirrels were seen doing different things during the "
    "October 2018 census. Use the sidebar to change what you see."
)

#Sidebar controls
st.sidebar.header("Filters")
behavior = st.sidebar.selectbox(
    "Behavior", list(BEHAVIORS.keys()), format_func=lambda k: BEHAVIORS[k]
)
shift = st.sidebar.radio("Time of day", ["Both", "AM", "PM"])
location = st.sidebar.selectbox(
    "Where in the park", ["All", "Ground Plane", "Above Ground"]
)
fur_options = ["All"] + sorted(df["primary_fur_color"].unique())
fur = st.sidebar.selectbox("Primary fur color", fur_options)
min_sightings = st.sidebar.slider("Minimum sightings per hectare", 1, 30, 5)
num_to_show = st.sidebar.slider("Number of hectares to show", 5, 50, 10)
sort_by = st.sidebar.radio("Order hectares by", ["Share (%)", "Hectare ID (A-Z)"])
reverse = st.sidebar.checkbox("Reverse the order")

# Applying filters. make a filter data frame so that the original data is not touched
filtered = df.copy()
#for these three conditions, unless the "both" or "all" option is selected, the dataframe is updated to only show the selected side. 
if shift != "Both":
    filtered = filtered[filtered["shift"] == shift]
if location != "All":
    filtered = filtered[filtered["location"] == location]
if fur != "All":
    filtered = filtered[filtered["primary_fur_color"] == fur]

#main analysis of selected behavior
st.header(f"Where are squirrels most often {BEHAVIORS[behavior].lower()}?")

#error if no options are found
if filtered.empty:
    st.warning("No sightings match these filters. Try choosing 'All' somewhere.")
else:
    by_hectare = (
        #seperates observations into groups based on hectare ID
        filtered.groupby("hectare")[behavior]
        .agg(sightings="count", doing_it="sum", share="mean")
        .reset_index()
    )
    #only counts hectares with over the minimum required observations
    by_hectare = by_hectare[by_hectare["sightings"] >= min_sightings]

    if by_hectare.empty:
        st.info("No hectare has that many sightings. Lower the minimum on the sidebar.")
    else:
        by_hectare["share_pct"] = (by_hectare["share"] * 100).round(1)
        if sort_by == "Share (%)":
            #used to break ties. if share is equal, hectare id determines order
            sort_cols = ["share_pct", "hectare"]
            ascending = [False, True]  # highest share first
            order_text = "highest share first"
        else:
            sort_cols = ["hectare"]
            ascending = [True]  # A-Z / 01A first
            order_text = "hectare ID, A to Z"
        if reverse:
            ascending = [not a for a in ascending]
            order_text = "reversed: " + order_text
        top = by_hectare.sort_values(sort_cols, ascending=ascending).head(num_to_show)
        st.dataframe(
            top[["hectare", "sightings", "doing_it", "share_pct"]].rename(
                columns={
                    "hectare": "Hectare",
                    "sightings": "Sightings",
                    "doing_it": f"{BEHAVIORS[behavior]} count",
                    "share_pct": "Share (%)",
                }
            ),
            hide_index=True,
        )
        st.caption(
            f"Showing {len(top)} of {len(by_hectare)} hectares that meet the minimum "
            f"({order_text}; ties broken by hectare ID)."
        )
        st.caption(
            "Share = squirrels seen doing the behavior ÷ all sightings in that "
            "hectare. Small hectares can look extreme, so raise the minimum "
            "sightings slider to be safe."
        )


# Interactive map
import numpy as np
import pydeck as pdk

#dictionary with reference area names, latitude, longitude
PARK_AREAS = [
    {"name": "The Pond (SE corner)", "lat": 40.7660, "lon": -73.9740},
    {"name": "Sheep Meadow", "lat": 40.7712, "lon": -73.9770},
    {"name": "The Mall", "lat": 40.7725, "lon": -73.9715},
    {"name": "Conservatory Water", "lat": 40.7737, "lon": -73.9664},
    {"name": "The Ramble", "lat": 40.7778, "lon": -73.9707},
    {"name": "Great Lawn", "lat": 40.7812, "lon": -73.9665},
    {"name": "Reservoir", "lat": 40.7855, "lon": -73.9625},
    {"name": "North Meadow", "lat": 40.7960, "lon": -73.9545},
    {"name": "Harlem Meer", "lat": 40.7970, "lon": -73.9515},
    {"name": "North Woods", "lat": 40.7970, "lon": -73.9590},
]
MAX_METERS = 350  #distance froma point for a squirrel to count towards it

def assign_area(data, areas=PARK_AREAS, max_meters=MAX_METERS):
    """Label each sighting with its nearest area, or 'Outside' if none is close."""
    # calculates distance form every observation to the 10 refernce areas
    dists = []
    for a in areas:
        dlat = (data["lat"] - a["lat"]) * 111_320
        #multiply by meters in one degree of longitude. add a cosine adjustment to account for longitude lines being closer at higher latitudes
        dlon = (data["lon"] - a["lon"]) * 111_320 * np.cos(np.radians(a["lat"]))
        #Pythagorean theorem
        dists.append(np.sqrt(dlat**2 + dlon**2))
    #combines all distance into one DF, columns givne name of refernce locations
    #using the minimum, finds the closest reference and checks if its within the max_meters
    dist_df = pd.concat(dists, axis=1)
    dist_df.columns = [a["name"] for a in areas]
    nearest = dist_df.idxmin(axis=1)
    return nearest.where(dist_df.min(axis=1) <= max_meters, "Outside")


st.header("Map: explore one area of the park")
st.write(
    "Pick one of the 10 areas. The map highlights it, and the stats below use "
    "the sightings within about 350 m of that spot (and your sidebar filters)."
)

areas_df = pd.DataFrame(PARK_AREAS)
# centers the map on the average latitude/longitude 
center_lat = areas_df["lat"].mean()
center_lon = areas_df["lon"].mean()

area_names = areas_df["name"].tolist()
#this allows the user to click instead of simply using the dropdown menu. 
if "pending_area" in st.session_state:
    st.session_state["area_choice"] = st.session_state.pop("pending_area")
#streamlit reruns the program when a user interacts. session_state preserves values across runs
#user clicking a dot results in the program saving that as a pending area, then transfer it over to the dropdown state.
chosen = st.selectbox("Area", area_names, key="area_choice")

areas_df["color"] = [
    [220, 50, 50, 230] if n == chosen else [40, 100, 200, 200] for n in area_names
]
#makes a smaller data frame showign only the information needed to display squirrel sightings
dots = filtered[["lat", "lon", "hectare"]].copy()
dots["name"] = "Hectare " + dots["hectare"]
chosen_row = areas_df[areas_df["name"] == chosen]

layers = [
    pdk.Layer(  # shaded circle showing the area around a refernce location
        "ScatterplotLayer", chosen_row, get_position=["lon", "lat"],
        get_radius=MAX_METERS, get_fill_color=[220, 50, 50, 40],
    ),
    pdk.Layer(  # every sighting that matches the sidebar filters
        "ScatterplotLayer", dots, get_position=["lon", "lat"],
        get_radius=6, get_fill_color=[110, 110, 110, 160], pickable=True,
    ),
    pdk.Layer(  # refernce areas
        "ScatterplotLayer", areas_df, get_position=["lon", "lat"],
        get_radius=60, get_fill_color="color", pickable=True, id="areas",
    ),
]

event = st.pydeck_chart(
    pdk.Deck(
        layers=layers,
        map_provider="carto",
        map_style="https://basemaps.cartocdn.com/gl/positron-gl-style/style.json",
        initial_view_state=pdk.ViewState(
            latitude=center_lat, longitude=center_lon, zoom=13, pitch=0
        ),
        tooltip={"text": "{name}"},
    ),
    height=600,
    # clicking dot reruns the app to update selection
    on_select="rerun",             
    selection_mode="single-object",
    key="park_map",
)

# if a blue area dot was clicked switch the dropdown to that area
clicked = event.selection.objects.get("areas", []) if event else []
if clicked:
    clicked_name = clicked[0]["name"]
    # only act on a NEW click, so the dropdown can still be used afterward
    if clicked_name != st.session_state.get("last_click"):
        st.session_state["last_click"] = clicked_name
        st.session_state["pending_area"] = clicked_name
        st.rerun()
st.caption("Blue/red dots = the 10 areas (red = selected). Gray dots = sightings.")

#stats for chosen area
labeled = filtered.copy()
labeled["area"] = assign_area(labeled)
in_area = labeled[labeled["area"] == chosen]

if in_area.empty:
    st.info("No sightings in this area with the current filters. Try 'All' in the sidebar.")
else:
    c1, c2, c3 = st.columns(3)
    c1.metric("Sightings in area", len(in_area))
    c2.metric("Most common fur color", in_area["primary_fur_color"].mode()[0])
    c3.metric("Share above ground", f"{(in_area['location'] == 'Above Ground').mean() * 100:.0f}%")

    compare = pd.DataFrame({
        "Behavior": [BEHAVIORS[b] for b in BEHAVIORS],
        f"{chosen} (%)": [(in_area[b].mean() * 100).round(1) for b in BEHAVIORS],
        "Whole park (%)": [(filtered[b].mean() * 100).round(1) for b in BEHAVIORS],
    })
    st.dataframe(compare, hide_index=True)
    st.caption(
        "Compares how often squirrels in this area were seen doing each behavior "
        "against the whole park (same filters). Areas with few sightings can swing a lot."
    )
