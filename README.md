## Video-demo: https://drive.google.com/drive/folders/1dgfdSzNLTi4L1lRamqDh2ZP0eKzzBlcm?usp=share_link
# Agentic Document Filler

Aplicație Python pentru completarea automată a formularelor DOCX folosind date dintr-un fișier JSON, printr-o abordare hibridă bazată pe reguli deterministe și agenți AI.

## 1. Cerințe

- Python 3.12
- uv
- Docker și Docker Compose
- Cheie API OpenAI

## 2. Dependențe

| Bibliotecă | Rol |
|---|---|
| `langgraph` | Orchestrarea workflow-ului multi-agent |
| `langchain-core` | Componente pentru interacțiunea cu LLM-ul |
| `langchain-openai` | Integrarea modelului OpenAI |
| `openai` | Gestionarea erorilor API |
| `pydantic` | Modelarea și validarea datelor |
| `pydantic-settings` | Gestionarea configurației aplicației |
| `lxml` | Citirea și modificarea structurii XML a documentelor DOCX |
| `psycopg` | Conectarea la baza de date PostgreSQL |
| `ruff` | Verificarea și formatarea codului (dependență de dezvoltare) |

Dependențele sunt declarate în `pyproject.toml`, iar versiunile rezolvate sunt păstrate în `uv.lock`.

## 3. Instalare și configurare

### 3.1. Clonarea repository-ului

```bash
git clone https://github.com/Diana92300/document-filling-agent.git
cd document-filling-agent
```

### 3.2. Instalarea dependențelor

```bash
uv sync
```

### 3.3. Configurarea variabilelor de mediu

```bash
cp .env.example .env
```

Se completează fișierul `.env` cu cheia API OpenAI și credențialele pentru PostgreSQL.

### 3.4. Pornirea bazei de date

```bash
docker compose up -d
```

Schema bazei de date este inițializată automat la prima pornire cu un volum nou, prin scriptul `db/schema.sql`.

PostgreSQL este utilizat pentru persistarea planurilor de mapare și reproducerea rezultatelor fără apeluri LLM suplimentare.

## 4. Rularea aplicației

Din directorul rădăcină al proiectului:

```bash
uv run python -m src.main \
  data/input/output_forms_v01.docx \
  data/input/input_data.json \
  --expose-values
```

Aplicația primește două fișiere de intrare:

- Documentul DOCX.
- Fișierul JSON.

Documentul completat este salvat implicit în directorul `data/output/`, respectând convenția de denumire `<original_name>.filled.docx`.


### 4.1. Argumente CLI

| Argument | Descriere |
|---|---|
| `template` | Calea către documentul DOCX original |
| `data` | Calea către fișierul JSON |
| `--output-dir` | Directorul în care sunt salvate rezultatele |
| `--expose-values` | Permite transmiterea valorilor JSON către modelul AI |
| `--no-replay` | Execută o mapare AI nouă, fără citirea sau salvarea planului în PostgreSQL |
| `--report` | Generează raportul JSON de execuție |

Pentru afișarea tuturor argumentelor disponibile:

```bash
uv run python -m src.main --help
```

## 5. Arhitectura sistemului

![Arhitectura sistemului agentic](docs/diagrama.jpg)

Workflow-ul agentic este orchestrat prin LangGraph și utilizează trei agenți specializați:

- **Context Agent** – interpretează semnificația câmpurilor, identifică entitățile, rolurile și categoriile informațiilor.
- **Mapping Agent** – asociază câmpurile cu cheile corespunzătoare din JSON și stabilește transformările necesare.
- **Review Agent** – analizează mapările, identifică problemele și transmite feedback către Mapping Agent.

Mapping Agent utilizează componenta auxiliară **Data Helper** pentru clasificarea și identificarea cheilor relevante din JSON.

Procesarea grupurilor de câmpuri se realizează concurent, iar workflow-ul permite maximum o rundă de corecții, urmată de un review final.

Completarea documentului și validarea structurală sunt realizate determinist, independent de modelul AI.

## 6. Abordarea cerințelor funcționale

### 6.1. Păstrarea layoutului (Layout preservation)

Pentru manipularea documentelor DOCX am ales bibliotecile zipfile și lxml, care permit accesul direct la structura XML a documentului.

Documentul nu este reconstruit de la zero. Aplicația creează o copie a documentului original și modifică punctual elementele XML care conțin câmpurile identificate pentru completare. Componentele interne care nu necesită modificări sunt copiate fără alterare.

După completare, un validator structural verifică integritatea documentului, proprietățile tabelelor și secțiunilor, structura celulelor și păstrarea componentelor nemodificate.

###  6.2. Text wrapping și paragrafe

Completarea câmpurilor se realizează la nivelul elementelor XML w:r (run) și w:t (text), fără înlocuirea integrală a paragrafelor.

Pentru valorile care depășesc spațiul rezervat, aplicația nu trunchiază textul, lăsând gestionarea încadrării acestuia în responsabilitatea Word.

Valorile care conțin caractere de tip newline sunt tratate, în contextele suportate, prin inserarea unor paragrafe XML noi, cu preluarea proprietăților de formatare relevante din paragraful original.

Pentru reducerea deplasărilor de conținut, aplicația utilizează și o estimare deterministă a lățimii textului introdus.

###  6.3. Formatul rezultatului (Output format)

Aplicația generează un document în format DOCX, într-un director separat, fără modificarea fișierului de intrare.

Convenția de denumire este <original_name>.filled.docx.

### 6.4. Câmpuri cu apariții multiple (Multiple occurrences)

Toate aparițiile detectate ale câmpurilor din document sunt analizate individual, inclusiv cele din tabele, antete și subsoluri.

Context Agent identifică semnificația câmpurilor, entitățile și rolurile asociate, iar Mapping Agent utilizează aceste informații pentru selectarea surselor corespunzătoare din JSON.

Review Agent analizează global mapările pentru identificarea potențialelor inconsistențe și transmite feedback către Mapping Agent.

Această abordare permite tratarea câmpurilor repetitive inclusiv atunci când etichetele acestora diferă, însă consistența semantică nu este garantată în toate situațiile.

###  6.5. Unicode și caractere speciale

Datele sunt procesate utilizând șirurile Unicode native din Python, iar documentele XML sunt serializate utilizând codificarea UTF-8.

Diacriticele și caracterele speciale sunt suportate, fără conversie la ASCII. Spațiile pot fi adaptate în etapa de completare pentru gestionarea încadrării textului.

###  6.6. Tehnologii utilizate (Tooling constraints)

Logica aplicației este implementată integral în Python.

LangGraph este utilizat pentru orchestrarea workflow-ului multi-agent, gestionarea stării, procesarea concurentă și implementarea buclei de feedback.

Componentele LangChain sunt utilizate pentru integrarea modelului OpenAI, tool calling și structured output, iar Pydantic pentru definirea și validarea structurilor de date.

Manipularea documentului DOCX este realizată determinist, independent de modelul AI, prin zipfile și lxml.

###  6.7. Determinism

Pentru a separa comportamentul nedeterminist al modelului AI de procesul de completare a documentului, aplicația utilizează două moduri de execuție:

AI Discovery – generează planul de mapare prin workflow-ul agentic și îl persistă în PostgreSQL dacă execuția este completă tehnic.

Exact Replay – reutilizează planul persistent pentru aceleași fișiere de intrare, configurații și versiuni, fără apeluri suplimentare către LLM.

Planurile sunt identificate prin amprente SHA-256 ale datelor de intrare și prin parametrii de configurare și versionare.

## 7. Limitări cunoscute și justificări tehnice

- **Acuratețea mapărilor:** LLM-ul poate interpreta greșit câmpurile ambigue sau valorile compuse. Pentru reducerea erorilor, este utilizată o rundă de corecții bazată pe feedback.
- **Păstrarea layoutului:** valorile care depășesc spațiul rezervat pot modifica paginarea. Validarea este structurală, nu vizuală.
- **Transformarea datelor:** setul de transformări implementat nu acoperă toate combinațiile posibile de valori compuse.
- **Generalizare:** regulile de detectare și segmentare sunt adaptate documentului furnizat și pot necesita ajustări pentru alte tipuri de formulare.
- **Determinism:** reproductibilitatea depinde de existența planului persistent în PostgreSQL, nu de comportamentul determinist al LLM-ului.
- **Dependențe externe:** generarea inițială a mapărilor depinde de disponibilitate silimitele API-ului OpenAI.
