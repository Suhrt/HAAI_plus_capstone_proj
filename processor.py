import torch
import utils
import pandas as pd
import os
from PIL import Image

from langchain.agents import AgentExecutor, create_react_agent, Tool
from langchain_experimental.agents.agent_toolkits import create_pandas_dataframe_agent
from langchain.prompts import PromptTemplate
from langchain.memory import ConversationBufferMemory
from langchain_community.tools.pubmed.tool import PubmedQueryRun

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_experimental.tools import PythonAstREPLTool

import open_clip
import pytesseract

# pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
# python_repl_tool = PythonAstREPLTool(allow_dangerous_code=True)



class ConversationalMedicalAgent:
    def __init__(self, faiss_index_path: str = "faiss_index"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        os.environ["GOOGLE_API_KEY"] = "AIzaSyBuBfmDUdpWv4vaoFG_1H_C2Ug5XPNABqU"
        self.llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
        self.embedding_model = HuggingFaceEmbeddings(model_name="emilyalsentzer/Bio_ClinicalBERT")
        self.biomed_model, self.biomed_processor, _ = open_clip.create_model_and_transforms(
            'hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224',
            pretrained='hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224'
        )
        self.biomed_model = self.biomed_model.to(self.device)
        self.biomed_tokenizer = open_clip.get_tokenizer('hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')
        self.memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
        self.vector_store = None
        self.faiss_index_path = faiss_index_path
        self.current_image_path = None
        self.current_dataframe_path = None
        self.sources = []
        try:
            self.vector_store = FAISS.load_local(self.faiss_index_path, self.embedding_model)
        except Exception:
            self.vector_store = None
        tools = [
            Tool(
                name="DocumentSearch",
                func=self.search_documents,
                description="Search patient's clinical notes, reports, or transcribed audio."
            ),
            Tool(
                name="ImageAnalyzer",
                func=self.analyze_image,
                description="Analyzes a medical image using BiomedCLIP and suggests probable findings."
            ),
            Tool(
                name="LabResultAnalyzer",
                func=self.analyze_structured_data,
                description="Analyze structured lab data like CSV files."
            ),
            PubmedQueryRun()
        ]
        agent_prompt = PromptTemplate.from_template("""
        You are a helpful AI medical assistant. Your goal is to answer questions based on the available tools.
        Always respond using the format specified below.

        {tools}

        Use this strict format:
        Question: the user's input question
        Thought: You should always think about what to do.
        Action: the action to take, should be one of [{tool_names}]
        Action Input: the input to the action
        Observation: the result of the action
        ... (this Thought/Action/Action Input/Observation can repeat N times)
        Thought: I now know the final answer.
        Final Answer: the final answer to the original input question.

        Previous conversation history:
        {chat_history}

        New question: {input}
        {agent_scratchpad}
        """)

        agent = create_react_agent(self.llm, tools, agent_prompt)
        self.agent_executor = AgentExecutor(agent=agent, tools=tools, memory=self.memory, verbose=True, handle_parsing_errors=True)
    
        self.brand_name_sanitizer_prompt = PromptTemplate.from_template("""
        You are a text processing utility. Your task is to replace medication brand names with their generic equivalents.
        If a drug is already a generic name, do not change it or add any notes.
        Output only the final text containing the generic names.

        Example 1:
        Original Text: "The patient was prescribed Advil and Amoxil."
        Modified Text: "The patient was prescribed Ibuprofen and Amoxicillin."

        Example 2:
        Original Text: "Take Cefixime daily."
        Modified Text: "Take Cefixime daily."

        Original Text: "{text}"
        Modified Text:
        """)
        
        self.contextual_query_prompt = PromptTemplate.from_template("""
        Based on the following conversation history and the new question, generate a concise, standalone search query that can be used to find the most relevant information in a clinical document.

        Conversation History:
        ---
        {chat_history}
        ---

        New Question: "{query}"

        Refined Search Query:
        """)


    def _add_source(self, tool_name, query, result):
        self.sources.append({"tool": tool_name, "input": query, "result": result.strip()})
        return result

    def search_documents(self, query: str) -> str:
        if not self.vector_store:
            return "No documents uploaded."

        chat_history_messages = self.memory.chat_memory.messages
        chat_history_str = "\n".join(
            [f"{'User' if msg.type == 'human' else 'AI'}: {msg.content}" for msg in chat_history_messages]
        )

        refined_query = self.llm.invoke(
            self.contextual_query_prompt.format(chat_history=chat_history_str, query=query)
        ).content

        retriever = self.vector_store.as_retriever()
        docs = retriever.invoke(refined_query)
        result = "\n\n".join([doc.page_content for doc in docs]) if docs else "No relevant information found."
        return self._add_source("DocumentSearch", refined_query, result)

    def analyze_image(self, query: str, top_n: int = 3) -> str:
        if not self.current_image_path:
            return "No image uploaded."
        try:
            # 1️⃣ Load and preprocess the image
            image = utils.load_and_preprocess_image(self.current_image_path)
            image_input = self.biomed_processor(image).unsqueeze(0).to(self.device)
    
            # 2️⃣ Load conversation history
            chat_history_messages = self.memory.chat_memory.messages
            chat_history_str = "\n".join(
                [f"{'User' if msg.type == 'human' else 'AI'}: {msg.content}" for msg in chat_history_messages]
            )
    
            # 3️⃣ Use LLM to generate candidate DD labels
            dd_prompt = PromptTemplate.from_template("""
            You are a medical expert. Given the patient query and history, generate a list of likely differential diagnoses (DD) as concise labels (comma-separated):
            ---
            {chat_history}
            ---
            Patient query: "{query}"
            """)
            dd_response = self.llm.invoke(dd_prompt.format(query=query, chat_history=chat_history_str))
            candidate_labels = [label.strip() for label in dd_response.content.split(",") if label.strip()]
    
            if not candidate_labels:
                return "Could not generate candidate differential diagnoses. Please try rephrasing the query."
    
            # 4️⃣ Encode image and candidate labels with BioMed-CLIP
            text_inputs = self.biomed_tokenizer(candidate_labels)
            with torch.no_grad():
                img_features = self.biomed_model.encode_image(image_input)
                txt_features = self.biomed_model.encode_text(text_inputs)
                img_features = img_features / img_features.norm(dim=-1, keepdim=True)
                txt_features = txt_features / txt_features.norm(dim=-1, keepdim=True)
                logits_per_image = img_features @ txt_features.T
                probs = logits_per_image.softmax(dim=1)[0]
    
            # 5️⃣ Select top-N labels
            top_probs, top_indices = probs.topk(min(top_n, len(candidate_labels)))
            top_labels = [candidate_labels[i] for i in top_indices.tolist()]
            top_probs = [p.item() for p in top_probs]
    
            # 6️⃣ Synthesize final answer with LLM
            top_labels_str = "\n".join([f"- {label}: {prob:.1%}" for label, prob in zip(top_labels, top_probs)])
            synthesis_prompt = PromptTemplate.from_template("""
            You are a medical AI assistant interpreting image analysis results for a clinician.
            Here is the relevant conversation history:
            ---
            {chat_history}
            ---
            The user's latest question was: "{query}"
    
            The image-text similarity analysis produced the following confidence scores for the top differential diagnoses:
            {top_labels_str}
    
            Based *only* on these scores and the conversation history, provide a direct, concise, and neutral-toned answer to the user's question.
            Start your response by stating the most likely finding, and include other plausible findings if relevant. Do not add disclaimers or advice.
            """)
    
            final_answer = self.llm.invoke(
                synthesis_prompt.format(
                    query=query,
                    top_labels_str=top_labels_str,
                    chat_history=chat_history_str
                )
            ).content
    
            return self._add_source("ImageAnalyzer", query, final_answer)
    
        except Exception as e:
            return f"Error analyzing image: {e}"


    def analyze_structured_data(self, query: str) -> str:
        if not self.current_dataframe_path:
            return "No structured data uploaded."
        try:
            chat_history_messages = self.memory.chat_memory.messages
            chat_history_str = "\n".join(
                [f"{'User' if msg.type == 'human' else 'AI'}: {msg.content}" for msg in chat_history_messages]
            )

            pandas_query_prompt = PromptTemplate.from_template("""
            Based on the conversation history and the new question, generate a concise query for a pandas dataframe.
            The query should be a clear instruction for data analysis.

            Conversation History:
            ---
            {chat_history}
            ---

            New Question: "{query}"

            Refined Pandas Query:
            """)
            
            refined_query = self.llm.invoke(
                pandas_query_prompt.format(chat_history=chat_history_str, query=query)
            ).content

            df = pd.read_csv(self.current_dataframe_path)
            pandas_agent_executor = create_pandas_dataframe_agent(self.llm, df, verbose=True)
            raw_result = pandas_agent_executor.invoke(refined_query).get("output", "Could not analyze the data.")
            
            summary_prompt = PromptTemplate.from_template("""
            You are a medical AI assistant. 
            The user asked: "{query}"

            Here is the raw analysis from the structured data (CSV), based on the refined query "{refined_query}":

            {raw_result}

            Summarize this in a concise, clinically meaningful way as a doctor would explain to another clinician, keeping the original question in mind.
            """)
            summary = self.llm.invoke(
                summary_prompt.format(query=query, refined_query=refined_query, raw_result=raw_result)
            ).content
            return self._add_source("LabResultAnalyzer", refined_query, summary)
        except Exception as e:
            return f"Error analyzing structured data: {e}"

    def _replace_brand_names(self, text: str) -> str:
        response = self.llm.invoke(self.brand_name_sanitizer_prompt.format(text=text))
        return response.content.strip()

    def invoke(self, user_input: str) -> dict:
        self.sources = []
        response = self.agent_executor.invoke({"input": user_input})
        final_answer = response.get("output", "I could not process the request.")
        sanitized_answer = self._replace_brand_names(final_answer)
        return {"answer": sanitized_answer, "sources": self.sources}

    def ingest_audio_document(self, file_path: str):
        if not hasattr(self, 'audio_transcriber'):
            return "Audio transcription service is not configured."
        result = self.audio_transcriber.transcribe(file_path)
        docs = utils.load_and_split_text(file_path, is_transcribed_text=True, text_content=result["text"])
        if self.vector_store is None:
            self.vector_store = FAISS.from_documents(docs, self.embedding_model)
        else:
            self.vector_store.add_documents(docs)
        self.vector_store.save_local(self.faiss_index_path)
        return f"Audio '{file_path}' transcribed and added."

    def add_text_document(self, file_path: str):
        docs = utils.load_and_split_text(file_path)
        if self.vector_store is None:
            self.vector_store = FAISS.from_documents(docs, self.embedding_model)
        else:
            self.vector_store.add_documents(docs)
        self.vector_store.save_local(self.faiss_index_path)
        return f"Document '{file_path}' processed."

    def set_current_image(self, file_path: str):
        self.current_image_path = file_path
        return f"Image '{file_path}' is set."

    def set_current_dataframe(self, file_path: str):
        self.current_dataframe_path = file_path
        return f"Structured data file '{file_path}' is set."


