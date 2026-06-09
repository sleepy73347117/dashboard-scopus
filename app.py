import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import re

# Configuración de la página
st.set_page_config(
    page_title="Dashboard Scopus - Transformers en Biomedicina",
    page_icon="📊",
    layout="wide"
)

# Título principal
st.title("📊 Análisis de Artículos Científicos - Scopus")
st.markdown("---")

# Sidebar con información del proyecto y UX mejorado
with st.sidebar:
    st.header("🔍 Sobre este Dashboard")
    st.markdown("""
    **📌 Pregunta de investigación:**  
    ¿Cuáles son las principales tendencias y los artículos más citados sobre el uso de transformers (BERT, GPT) en el procesamiento de lenguaje natural aplicado a la biomedicina entre 2019 y 2024?
    
    **🔑 Keywords:**  
    `transformer` • `BERT` • `biomedical` • `NLP`
    
    **📂 Fuente de datos:**  
    Scopus (234 artículos descargados en 2024)
    
    **⚙️ Operadores booleanos:**  
    `(TITLE-ABS-KEY(transformer) OR TITLE-ABS-KEY(BERT)) AND TITLE-ABS-KEY(biomedical) AND TITLE-ABS-KEY(NLP)`
    """)
    
    st.markdown("---")
    
    st.markdown("""
    ### 💡 ¿Cómo usar este dashboard?
    1. Sube tu archivo CSV de Scopus
    2. Explora las métricas y gráficos
    3. Interactúa con las tablas y filtros
    """)
    
    st.markdown("---")
    st.markdown("📌 **Proyecto PA3_ML**")
    st.markdown("🎓 Dashboard académico")

# Carga de archivo CSV
st.subheader("📂 Cargar archivo de datos")

uploaded_file = st.file_uploader("Sube tu archivo CSV exportado desde Scopus", type="csv")

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file, encoding='utf-8')
        st.success(f"✅ Archivo cargado correctamente. {len(df)} artículos encontrados.")
        
        with st.expander("📋 Ver vista previa de los datos"):
            st.dataframe(df.head(10))
            
    except Exception as e:
        st.error(f"Error al leer el archivo: {e}")
        st.stop()
else:
    st.info("⚠️ Por favor, sube tu archivo CSV de Scopus para comenzar el análisis.")
    st.stop()

# Limpiar nombres de columnas
df.columns = df.columns.str.strip()
df.columns = df.columns.str.replace('\n', '')

# Mapeo de columnas
col_mapping = {
    'Authors': ['Authors', 'Author(s)', 'author', 'Autor'],
    'Title': ['Title', 'Document Title', 'Article Title', 'title', 'Título'],
    'Year': ['Year', 'Year', 'year', 'Año', 'Publication Year'],
    'Cited by': ['Cited by', 'Citations', 'Cited By', 'citations', 'Citas'],
    'DOI': ['DOI', 'doi', 'Doi'],
    'Source title': ['Source title', 'Source', 'Journal', 'Publication Name', 'source title', 'Fuente'],
    'Abstract': ['Abstract', 'abstract', 'Resumen', 'ABSTRACT']
}

def find_column_name(df, possible_names):
    for name in possible_names:
        if name in df.columns:
            return name
    return None

authors_col = find_column_name(df, col_mapping['Authors'])
title_col = find_column_name(df, col_mapping['Title'])
year_col = find_column_name(df, col_mapping['Year'])
citations_col = find_column_name(df, col_mapping['Cited by'])
doi_col = find_column_name(df, col_mapping['DOI'])
source_col = find_column_name(df, col_mapping['Source title'])
abstract_col = find_column_name(df, col_mapping['Abstract'])

if authors_col is None:
    st.warning(f"Columnas disponibles en tu archivo: {list(df.columns)}")
    st.stop()

# Métricas principales
st.subheader("📈 Métricas Generales")
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("📄 Total de artículos", len(df))

with col2:
    if year_col:
        anos = df[year_col].dropna().astype(int)
        min_year = int(anos.min())
        max_year = int(anos.max())
        st.metric("📅 Rango de años", f"{min_year} - {max_year}")

with col3:
    if citations_col:
        total_citas = df[citations_col].dropna().sum()
        st.metric("📊 Total de citas", f"{int(total_citas):,}")

with col4:
    if source_col:
        num_journals = df[source_col].nunique()
        st.metric("📚 Fuentes distintas", num_journals)

st.markdown("---")

# Gráfico 1: Publicaciones por año
if year_col:
    st.subheader("📅 Tendencia de publicaciones por año")
    df_year = df[year_col].dropna().astype(int).value_counts().sort_index().reset_index()
    df_year.columns = ['Año', 'Cantidad']
    fig_years = px.bar(df_year, x='Año', y='Cantidad', 
                       title="Artículos publicados por año",
                       labels={'Año': 'Año de publicación', 'Cantidad': 'Número de artículos'},
                       color='Cantidad',
                       color_continuous_scale='Blues')
    fig_years.update_layout(showlegend=False)
    st.plotly_chart(fig_years, use_container_width=True)

# Gráfico 2: Top 10 artículos más citados
if citations_col and title_col:
    st.subheader("🏆 Top 10 Artículos más citados")
    df_cited = df[[title_col, citations_col, authors_col]].dropna()
    df_cited[citations_col] = pd.to_numeric(df_cited[citations_col], errors='coerce')
    df_cited = df_cited.dropna(subset=[citations_col])
    df_top = df_cited.nlargest(10, citations_col)
    
    fig_cited = px.bar(df_top, 
                       x=citations_col, 
                       y=title_col,
                       orientation='h',
                       title="Top 10 artículos por número de citas",
                       labels={citations_col: 'Número de citas', title_col: 'Título'},
                       color=citations_col,
                       color_continuous_scale='Reds')
    fig_cited.update_layout(yaxis={'categoryorder': 'total ascending'})
    st.plotly_chart(fig_cited, use_container_width=True)

# Gráfico 3: Fuentes más productivas
if source_col:
    st.subheader("📚 Fuentes más productivas")
    df_sources = df[source_col].dropna().value_counts().head(10).reset_index()
    df_sources.columns = ['Fuente', 'Cantidad']
    fig_sources = px.pie(df_sources, values='Cantidad', names='Fuente',
                         title="Top 10 fuentes por cantidad de artículos",
                         hole=0.3)
    st.plotly_chart(fig_sources, use_container_width=True)

# Gráfico 4: Relación citas vs años
if year_col and citations_col:
    st.subheader("📊 Relación entre año de publicación y citas recibidas")
    df_citations_year = df[[year_col, citations_col]].dropna()
    df_citations_year[year_col] = df_citations_year[year_col].astype(int)
    df_citations_year[citations_col] = pd.to_numeric(df_citations_year[citations_col], errors='coerce')
    df_citations_year = df_citations_year.dropna()
    
    fig_scatter = px.scatter(df_citations_year, 
                             x=year_col, 
                             y=citations_col,
                             title="Distribución de citas por año",
                             labels={year_col: 'Año', citations_col: 'Citas'},
                             opacity=0.6,
                             trendline="ols")
    st.plotly_chart(fig_scatter, use_container_width=True)

# NUEVO: Gráfico 5 - Nube de palabras (para mejorar calificación)
if abstract_col:
    st.subheader("☁️ Nube de palabras de los abstracts")
    
    # Limpiar abstracts
    abstracts_text = " ".join(df[abstract_col].dropna().astype(str))
    
    # Palabras comunes en inglés para excluir
    stop_words = set([
        'the', 'and', 'of', 'to', 'in', 'a', 'is', 'that', 'for', 'on', 'with', 
        'this', 'are', 'as', 'by', 'be', 'from', 'at', 'an', 'was', 'were', 'have',
        'has', 'had', 'been', 'will', 'would', 'could', 'should', 'can', 'may',
        'using', 'used', 'use', 'also', 'so', 'but', 'or', 'not', 'no', 'only',
        'very', 'just', 'like', 'well', 'into', 'through', 'during', 'without',
        'methods', 'results', 'conclusion', 'background', 'objective', 'study',
        'we', 'our', 'they', 'their', 'them', 'these', 'those', 'some', 'such'
    ])
    
    for word in stop_words:
        abstracts_text = re.sub(r'\b' + word + r'\b', '', abstracts_text, flags=re.IGNORECASE)
    
    try:
        wordcloud = WordCloud(width=800, height=400, 
                              background_color='white',
                              colormap='viridis',
                              max_words=100).generate(abstracts_text)
        
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.imshow(wordcloud, interpolation='bilinear')
        ax.axis('off')
        st.pyplot(fig)
        st.caption("Las palabras más frecuentes en los resúmenes de los artículos")
    except Exception as e:
        st.info("No se pudo generar la nube de palabras. Datos insuficientes.")

# Tabla completa
st.subheader("📑 Tabla completa de artículos")
st.dataframe(df, use_container_width=True)

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: gray;">
    <p>📊 Dashboard desarrollado para el proyecto PA3_ML | Datos obtenidos desde Scopus</p>
    <p>🔬 Análisis de tendencias en Transformers y BERT para aplicaciones biomédicas</p>
</div>
""", unsafe_allow_html=True)