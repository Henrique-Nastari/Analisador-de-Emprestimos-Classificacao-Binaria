# Análise de Risco de Crédito (Binary Loan Classification)

Este projeto implementa uma solução de Machine Learning de ponta a ponta para classificar a aprovação de empréstimos, desde o processamento dos dados e treinamento de IA até a criação de uma interface Web interativa com FastAPI.

## 🚀 Tecnologias Utilizadas
- **Modelagem e ML:** Scikit-Learn, Imbalanced-Learn (SMOTE), Pandas
- **Backend/Web:** FastAPI, Uvicorn, Jinja2
- **Frontend:** HTML5, Vanilla CSS Premium (Dark Mode)

## 📁 Estrutura do Projeto
- `notebook/`: Contém o notebook de experimentação, limpeza de dados, Grid Search e exportação do Pipeline.
- `app/`: Aplicação Web completa.
  - `main.py`: Servidor FastAPI e rotas da API.
  - `model/`: Contém o `pipeline_final.pkl` (Pipeline completo: Tratadores + SMOTE + Regressão Logística).
  - `templates/` e `static/`: Interface gráfica para predição interativa.

## ⚙️ Como Executar

1. **Clone o repositório:**
   ```bash
   git clone https://github.com/SEU_USUARIO/classificacao_binaria_emprestimos.git
   cd classificacao_binaria_emprestimos
   ```

2. **Crie e ative um ambiente virtual:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Instale as dependências:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Inicie o servidor Web:**
   ```bash
   uvicorn app.main:app --reload
   ```

5. Acesse `http://localhost:8000` no seu navegador.
