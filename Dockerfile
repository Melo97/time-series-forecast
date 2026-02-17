FROM python:3.13.2
RUN pip install poetry
WORKDIR /app
COPY . /app

# Instalar dependências de sistema para compilar o Prophet/CmdStan
RUN apt-get update && apt-get install -y \
    build-essential \
    cmake \
    && rm -rf /var/lib/apt/lists/*

RUN poetry install
EXPOSE 8501
ENTRYPOINT ["poetry", "run", "streamlit", "run", "dashboard/app.py", "--server.port=8501", "--server.address=0.0.0.0"]