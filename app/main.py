from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import joblib
import pandas as pd
from pathlib import Path

app = FastAPI(title="Análise de Empréstimos", description="Classificação binária de aprovação de crédito")

# Configurar diretórios
BASE_DIR = Path(__file__).parent
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
templates = Jinja2Templates(directory=BASE_DIR / "templates")

# Carregar o pipeline treinado
MODEL_PATH = BASE_DIR / "model" / "pipeline_final.pkl"
try:
    pipeline_final = joblib.load(MODEL_PATH)
    print("✅ Pipeline carregado com sucesso!")
except Exception as e:
    print(f"⚠️ Erro ao carregar o modelo: {e}")
    pipeline_final = None

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    """Renderiza o formulário inicial."""
    return templates.TemplateResponse(request=request, name="index.html", context=None)

@app.post("/predict", response_class=HTMLResponse)
async def predict(
    request: Request,
    gender: str = Form(...),
    married: str = Form(...),
    dependents: str = Form(...),
    education: str = Form(...),
    self_employed: str = Form(...),
    applicant_income: float = Form(...),
    loan_amount: float = Form(...)
):
    """Recebe os dados do formulário, faz a predição e renderiza o resultado."""
    # A nossa Fase f manual substituiu o '3+' por '3' antes do pipeline.
    # Fazemos isso aqui também para reproduzir o comportamento do usuário.
    if dependents == '3+':
        dependents = '3'
        
    # Criamos um DataFrame com as colunas que o modelo espera
    dados_entrada = pd.DataFrame([{
        'Gender': gender,
        'Married': married,
        'Dependents': dependents,
        'Education': education,
        'Self_Employed': self_employed,
        'ApplicantIncome': applicant_income,
        'LoanAmount': loan_amount
    }])
    
    if pipeline_final is None:
        return HTMLResponse("Modelo não encontrado no servidor.", status_code=500)
        
    # Fazemos a predição e obtemos a probabilidade
    pred = pipeline_final.predict(dados_entrada)[0]
    proba = pipeline_final.predict_proba(dados_entrada)[0]
    
    # pred == 1 (Aprovado), pred == 0 (Negado)
    status = "Aprovado ✅" if pred == 1 else "Negado ❌"
    
    # A probabilidade exibe a certeza da classe que foi escolhida pelo modelo
    probabilidade_final = proba[1] if pred == 1 else proba[0]
    
    return templates.TemplateResponse(request=request, name="result.html", context={
        "status": status,
        "probabilidade": f"{probabilidade_final:.2%}",
        "dados": dados_entrada.iloc[0].to_dict()
    })
