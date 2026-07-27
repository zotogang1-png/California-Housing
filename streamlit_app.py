import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Prix des logements en Californie", layout="wide")
sns.set_theme(style="whitegrid")


@st.cache_data
def load_data():
    df = pd.read_csv("housing.csv")
    df["total_bedrooms"] = df["total_bedrooms"].fillna(df["total_bedrooms"].median())
    return df


df = load_data()

labels = {
    "housing_median_age": "Âge du logement",
    "total_rooms": "Nombre de pièces",
    "total_bedrooms": "Nombre de chambres",
    "population": "Population du secteur",
    "households": "Nombre de foyers",
    "median_income": "Revenu médian (x10k$)",
    "median_house_value": "Prix médian ($)",
}
num_cols = list(labels.keys())

st.sidebar.title("Filtres")
zones = sorted(df["ocean_proximity"].unique())
choix_zones = st.sidebar.multiselect("Zone", zones, default=zones)
prix_min, prix_max = int(df.median_house_value.min()), int(df.median_house_value.max())
choix_prix = st.sidebar.slider("Prix ($)", prix_min, prix_max, (prix_min, prix_max), step=5000)

df_f = df[df.ocean_proximity.isin(choix_zones) & df.median_house_value.between(*choix_prix)]
st.sidebar.write(f"{len(df_f)} logements sélectionnés sur {len(df)}")

st.title("Prix des logements en Californie")
st.write(
    "Analyse du jeu de données California Housing Prices pour identifier les facteurs "
    "les plus liés au prix des logements."
)

tab1, tab2, tab3 = st.tabs(["Statistiques descriptives", "Visualisations", "Rapport final"])

with tab1:
    desc = df_f[num_cols].describe().T[["mean", "50%", "std", "min", "max"]]
    desc.columns = ["Moyenne", "Médiane", "Écart-type", "Min", "Max"]
    desc.index = [labels[c] for c in desc.index]
    st.dataframe(desc.style.format("{:.1f}"), use_container_width=True)

    st.write("Prix par zone")
    st.dataframe(
        df_f.groupby("ocean_proximity").median_house_value.agg(["mean", "median", "count"])
        .rename(columns={"mean": "Prix moyen", "median": "Prix médian", "count": "Nb logements"})
        .sort_values("Prix moyen", ascending=False)
        .style.format({"Prix moyen": "${:,.0f}", "Prix médian": "${:,.0f}"}),
        use_container_width=True,
    )

with tab2:
    st.write("Distribution des prix")
    fig, ax = plt.subplots(figsize=(9, 4))
    sns.histplot(df_f.median_house_value, bins=50, kde=True, color="#3b6ea5", ax=ax)
    st.pyplot(fig)

    st.write("Prix selon la proximité de l'océan")
    fig, ax = plt.subplots(figsize=(9, 4))
    order = df_f.groupby("ocean_proximity").median_house_value.median().sort_values(ascending=False).index
    sns.boxplot(data=df_f, x="ocean_proximity", y="median_house_value", order=order, ax=ax)
    st.pyplot(fig)

    st.write("Corrélations entre variables")
    fig, ax = plt.subplots(figsize=(8, 6))
    corr = df_f[num_cols].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0,
                xticklabels=[labels[c] for c in corr.columns],
                yticklabels=[labels[c] for c in corr.columns], ax=ax)
    st.pyplot(fig)

with tab3:
    st.write(
        "Le revenu du quartier est de très loin le facteur le plus lié au prix des logements : "
        "plus les foyers d'un secteur gagnent bien leur vie, plus les biens s'y vendent cher."
    )
    st.write(
        "La localisation compte presque autant. Les logements proches de la côte ou de la baie "
        "se vendent nettement au-dessus de ceux situés à l'intérieur des terres."
    )
    st.write(
        "Le nombre de pièces ou la taille du foyer expliquent assez peu de chose pris isolément, "
        "et restent secondaires face au revenu et à l'emplacement."
    )
    st.write(
        "L'âge du bien joue peu : certains quartiers anciens mais bien placés gardent une bonne valeur."
    )

    st.subheader("Recommandations")
    st.write(
        "Le revenu moyen du quartier reste le meilleur repère pour situer un bien avant même de "
        "visiter les lieux, il vaut la peine d'en faire un critère de tri systématique."
    )
    st.write(
        "La proximité de l'eau est un argument de vente à mettre en avant clairement dans les annonces, "
        "l'écart de prix le justifie largement."
    )
    st.write(
        "Il est plus utile de raisonner par zone que sur l'ensemble du marché en même temps : les "
        "logiques de prix ne sont pas les mêmes sur la côte et à l'intérieur des terres."
    )
    st.write(
        "Les prix les plus élevés du jeu de données sont plafonnés à 500 001$, ce qui peut fausser "
        "les estimations sur le haut de gamme."
    )

    st.caption(f"Basé sur {len(df_f)} logements après filtrage.")