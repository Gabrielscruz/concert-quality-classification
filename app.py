import streamlit as st
import numpy as np
import pandas as pd
import pickle

# carrega modelo e encoder
@st.cache_resource
def carregar_modelo_encoder():
    with open("modelo.pkl", "rb") as f: 
        modelo = pickle.load(f)
    with open("encoder.pkl", "rb") as f: 
        encoder = pickle.load(f)
    return modelo, encoder

modelo, encoder = carregar_modelo_encoder()

st.title('Previsão de Qualidade de Show - Vibe+')

st.write('Preencha as informações abaixo pra projetar se o show será **mal avaliado** (1) ou não (0),')

# Inputs do usuário
fama = st.slider('Fama do artista (1 a 10)', 1, 10, 5)
preco = st.number_input('Preço do ingresso (R$)', min_value=0.0, value=100.0) 
dia_semana = st.selectbox('Dia da semana', ['Segunda', 'Terça', 'Quarta', 'Quinta', 'Sexta', 'Sábado', 'Domingo'])    
tipo_show = st.selectbox('Tipo de show', ['Pop', 'Rock', 'Eletrônico', 'Sertenejo'])


if st.button('Projetar qualidade do show'):
    entrada = pd.DataFrame({
        'Artista_Fama': [fama],
        'Preco_Ingresso': [preco],
        'Dia_Semana': [dia_semana],
        'Tipo_Show': [tipo_show],
    })

    entrada_encoded = encoder.transform(entrada[['Dia_Semana', 'Tipo_Show']]) 
    entrada_encoded_df = pd.DataFrame(
        entrada_encoded,
        columns=encoder.get_feature_names_out(['Dia_Semana', 'Tipo_Show'])
    )
    
    entrada_final = pd.concat([entrada[['Artista_Fama', 'Preco_Ingresso']].reset_index(drop=True), entrada_encoded_df], axis=1)

    pred = modelo.predict(entrada_final)[0]


    if pred == 1:
        st.error('O modelo preve que show será mal avaliado')
    else: 
        st.success('O modelo preve que show será bem     avaliado')




