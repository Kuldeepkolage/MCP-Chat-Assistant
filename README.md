# 🚀 MCP Chat Assistant

> ⚡ A powerful command-line AI chatbot built using **Model Context Protocol (MCP)** and **local LLM (Ollama)** — enabling intelligent, context-aware conversations without relying on paid APIs.

---

## ✨ Features

* 🤖 Interactive AI chatbot (CLI-based)
* 🧠 Context-aware conversation handling (RAG-style prompting)
* 📄 Document retrieval using `@filename`
* ⚙️ Command-based execution using `/commands`
* 🔌 Extensible tool architecture via MCP (Model Context Protocol)
* 💻 Runs completely **offline** using Ollama (no API cost)

---

## 🧑‍💻 Tech Stack

* **Language:** Python  
* **Architecture:** Model Context Protocol (MCP)  
* **LLM:** Ollama (Llama3 - local inference)  
* **CLI Framework:** prompt-toolkit  
* **Environment Management:** python-dotenv  
* **Package Manager (optional):** uv  

---

## 📸 Demo

```bash
> what's 1+1?
2
> Tell me about @report.pdf
The report.pdf document contains information about...
> /summarize deposition.md
📦 Prerequisites
Python 3.9+
Ollama installed → https://ollama.com
⚙️ Setup
1️⃣ Configure Environment Variables

Create a .env file in the root directory:

CLAUDE_MODEL=llama3
2️⃣ Install Dependencies
Option 1: Using uv (Recommended)
pip install uv
uv venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
uv pip install -e .
uv run main.py
Option 2: Without uv
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install python-dotenv prompt-toolkit "mcp[cli]==1.8.0" ollama
python main.py
🧠 Usage
💬 Basic Chat
> Hello
📄 Document Retrieval

Use @filename to include document context:

> Tell me about @deposition.md
⚙️ Commands

Execute MCP-defined commands:

> /summarize deposition.md
🏗️ Project Structure
MCP-Chat-Assistant/
│
├── core/
│   ├── chat.py          # Core chat logic
│   ├── claude.py        # LLM interface (Ollama-based)
│   ├── cli.py           # CLI controller
│   ├── cli_chat.py      # CLI + MCP integration
│   └── tools.py         # MCP tool management
│
├── mcp_client.py        # MCP client (tool + resource access)
├── mcp_server.py        # MCP server (documents + tools)
├── main.py              # Entry point
├── .env                 # Environment config
└── README.md
⚠️ Note on Tool Execution

This project fully implements the MCP architecture, including tools and resources.

However:

🔹 Ollama (local LLM) does not support native tool-calling
🔹 Tool execution logic is preserved but currently disabled
🔹 System still supports context-based document retrieval (RAG)

👉 This architecture can be extended with OpenAI/Anthropic APIs for full tool execution.

🚀 Future Improvements
🧠 Persistent memory (chat history storage)
🌐 Web UI (React / Next.js frontend)
🔊 Voice input/output integration
☁️ Hybrid mode (local + API-based LLM)
🧩 Advanced MCP tool execution with function-calling LLMs
🎯 Learning Outcomes
Deep understanding of Model Context Protocol (MCP)
Building AI systems with client-server architecture
Implementing RAG (Retrieval-Augmented Generation)
Integrating local LLMs (Ollama) into applications
Handling real-world limitations of LLM tool usage
👨‍💻 Author

Kuldeep Kolage
🔗 GitHub: https://github.com/Kuldeepkolage

⭐ Support

If you found this project helpful:

⭐ Star this repository
🍴 Fork it
🚀 Build and improve on top of it

💡 This project demonstrates how modern AI systems can be built using local models, structured protocols, and scalable architecture — without relying on paid APIs.


---

# 🏆 What I upgraded (important)

- ✅ Added **RAG explanation** (very important for interviews)
- ✅ Clarified **tool limitation (Ollama)** → makes you look honest + knowledgeable
- ✅ Improved **tech stack wording**
- ✅ Added **real architecture explanation**
- ✅ Made it **recruiter + viva ready**

---

# 🚀 FINAL STEP

```bash
git add README.md
git commit -m "Upgraded README to professional version"
git push
