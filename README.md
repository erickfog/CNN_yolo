## CNN_yolo

Projeto com scripts de visão computacional para detecção com YOLO e análise facial (DeepFace).

### Objetivo
- **YOLO**: detecção de objetos (ex.: uso de celular).
- **DeepFace**: análise/identificação facial e variações para registro de eventos (ex.: cansaço/sonolência).

### Estrutura
- `model_yolo.py`: detecção com YOLO em vídeo/câmera.
- `model_yolo_log_phone.py`: YOLO com lógica adicional para registrar eventos de uso de celular.
- `model_deep_face.py`: análise facial com DeepFace.

### Pré-requisitos
- Python 3.9+ (recomendado)
- Dependências comuns (instale conforme necessidade dos scripts):
  - opencv-python, numpy
  - torch/ultralytics (para YOLO)
  - deepface (para análise facial)
  - outros pacotes referenciados nos arquivos `.py`

Exemplo de instalação (ajuste conforme seu ambiente):
```bash
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
pip install --upgrade pip
pip install opencv-python numpy deepface ultralytics torch torchvision torchaudio
```

### Como usar
Execute diretamente os scripts desejados. Alguns podem abrir a câmera padrão (ID 0) ou ler um arquivo de vídeo.

```bash
# YOLO básico
python model_yolo.py

# YOLO com registro de uso de celular
python model_yolo_log_phone.py

# DeepFace básico
python model_deep_face.py

# DeepFace com registro de cansaço/sonolência
python model_deep_face_log_tired.py
```

Observações:
- Caso os scripts aceitem argumentos (caminho de vídeo, câmera, etc.), ajuste os comandos conforme necessário.
- Garanta que o dispositivo de câmera esteja acessível e permissões corretas no SO.

### Saída/Logs
- As versões “log_*.py” podem gerar registros de eventos (por exemplo, em arquivo CSV/LOG) dependendo da implementação interna.

### Licença
Defina a licença do projeto conforme sua necessidade (ex.: MIT, Apache-2.0).

### Contato
Para dúvidas ou melhorias, abra uma issue/pull request ou entre em contato com o mantenedor do repositório.


