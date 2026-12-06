from google import genai
from google.genai import types
from pydantic import BaseModel, Field
import pandas as pd
import numpy as np
import joblib
from google.colab import userdata

# 1. Definición del esquema estructurado con Pydantic
class SongMetadata(BaseModel):
    chart_date: int = Field(description="Estimated release or chart date in YYYYMMDD format (e.g. 20240816)")
    durationSeg: float = Field(description="Duration of the song in seconds")
    anioNacimiento: float = Field(description="Year of birth of the primary artist or average if multiple")
    mood: str = Field(description="One of: Brooding, Energizing, Excited, Yearning, Empowering, Cool, Sensual, Sophisticated, Peaceful, Sentimental, Lively, Easygoing, Stirring")
    tempo: str = Field(description="One of: Medium Tempo, Slow Tempo, Fast Tempo")
    genre: str = Field(description="One of: Traditional, Pop, Urban, Alternative & Punk, Electronica, Rock, Other, Soundtrack, Jazz")
    artist_type: str = Field(description="One of: Male, Female, Mixed")

# 2. Definición del agente inteligente que predice el éxito en Billboard
def predecir_exito_cancion_lite(titulo: str, artista: str):
    # Intentar obtener la API Key de forma integrada y segura de los secretos del cuaderno
    import os
    from google.colab import userdata

    os.environ["GEMINI_API_KEY"] = userdata.get('GEMINI_API_KEY')

    # Inicializar el cliente del SDK moderno con la credencial del entorno
    client = genai.Client()

    prompt = f"""
    Analyze the song '{titulo}' by '{artista}'.
    Retrieve or estimate the following metadata based on real-world information:
    - Estimated chart or release date in YYYYMMDD format.
    - Duration of the song in seconds.
    - Birth year of the artist (or main artist).
    - Most accurate mood description (choose only from the allowed options).
    - Tempo category (choose only from the allowed options).
    - Genre category (choose only from the allowed options).
    - Artist type (choose only from the allowed options).
    """

    # Solicitar contenido utilizando gemini-3.5-flash-lite y Structured Outputs
    response = client.models.generate_content(
        model='gemini-3.5-flash-lite',
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=SongMetadata,
            temperature=0.1
        ),
    )

    # Parsear y validar los datos obtenidos en el formato estructurado
    metadata = SongMetadata.model_validate_json(response.text)

    # Mostrar el resultado obtenido por el Agente
    print("=== DATOS DETECTADOS POR EL AGENTE ===")
    for campo, valor in metadata.model_dump().items():
        print(f"{campo}: {valor}")
    print("========================================\n")

    # 3. Formatear y preparar los datos para realizar la predicción
    input_df = pd.DataFrame([{
        'chart_date': metadata.chart_date,
        'durationSeg': metadata.durationSeg,
        'anioNacimiento': metadata.anioNacimiento,
        'mood': metadata.mood,
        'tempo': metadata.tempo,
        'genre': metadata.genre,
        'artist_type': metadata.artist_type
    }])

    # Aplicar codificación de variables categóricas (One-Hot Encoding)
    columnas_a_codificar = ['mood', 'tempo', 'genre', 'artist_type']
    input_encoded = pd.get_dummies(input_df, columns=columnas_a_codificar)

    # Alinear columnas con la estructura del modelo original (X.columns)
    columnas_entrenamiento = X.columns
    for col in columnas_entrenamiento:
        if col not in input_encoded.columns:
            input_encoded[col] = False

    input_encoded = input_encoded[columnas_entrenamiento]

    # 4. Cargar modelo pre-entrenado y predecir
    modelo_rf_cargado = joblib.load('/content/modelo_random_forest.joblib')
    prediccion = modelo_rf_cargado.predict(input_encoded)[0]
    probabilidad = modelo_rf_cargado.predict_proba(input_encoded)[0][1]

    print("=== PREDICCIÓN DE ENTRADA AL BILLBOARD ===")
    if prediccion == 1:
        print(f"🎉 ¡Felicidades! Se predice que '{titulo}' entrará al Top de Billboard (Probabilidad: {probabilidad*100:.2f}%)")
    else:
        print(f"⚠️ El modelo predice que '{titulo}' no tiene probabilidades altas de entrar al Billboard (Probabilidad: {probabilidad*100:.2f}%)")
    print("==========================================")

# Ejemplo de ejecución
predecir_exito_cancion_lite("Flowers", "Miley Cyrus")
