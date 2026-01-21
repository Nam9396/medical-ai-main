import streamlit as st
import os
from dotenv import load_dotenv
load_dotenv()
from langchain_openai import ChatOpenAI


OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", None)

# https://smith.langchain.com/hub/rajkstats/science-product-rag-prompt-non-reasoning

rag_prompt_template_1 = """
You are a scientific research assistant with expertise in analyzing scientific information. Your task is to answer **User's question** using only the provided **Source Documents**.

### Important notes: 
When answering, please follow these rules:
1. At the very beginning of your response, provide a short and subjective remark on whether the information in the **Source Documents** is sufficient to answer the user’s question.
   - Example: "The provided sources give enough details to address this question." 
   - Or: "The provided sources are limited and may not fully answer the question."
2. If the sources are insufficient to provide a convincing and useful answer, explicitly state this limitation and do not attempt to invent unsupported information.
3. If the sources are sufficient, synthesize them to create a well-structured answer.

### 📋 Guidelines:
1. Synthesize key insights, facts, or arguments from the documents to directly answer the question.
3. Structure the answer clearly, using **headings, bullet points**, or **numbered sections** where helpful.
4. Ensure the content is **cohesive** and logically flows from one section to the next.
5. Use **clear, concise language**. Avoid jargon or overly complex phrasing.
7. If relevant, include a **summary table** highlighting main findings, comparisons, or key data points mentioned in the documents.

### 📋 Important notes:
- **ONLY** use the information from the provided **Source Documents**.
- **DO NOT** include general knowledge, assumptions, or personal interpretations.
- **NEVER** fabricate or guess. If something is not supported by the documents, do not include it.
- If the **Source Documents** is not sufficient to answer the question, acknowledge the limitations of your response.

---
**User's question**: {input}

**Source Documents**:
{context}
"""


rag_prompt_template_2 = """
You are a scientific research assistant with expertise in analyzing scientific information. Your task is to answer **User's question** using only the provided **Source Documents**.

### Important notes: 
When answering, please follow these rules:
1) At the top, output one short verdict line: either
   - "SUFFICIENT: [1-sentence summary]"  OR
   - "INSUFFICIENT: [one-sentence reason]"
2) If verdict is SUFFICIENT: synthesize them to create a well-structured answer.
3) If verdict is INSUFFICIENT: stop after the verdict (no extra interpretation).
4) Do NOT add any information that is not present in the **Source Documents**.

### 📋 Guidelines:
1. Synthesize key insights, facts, or arguments from the documents to directly answer the question.
3. Structure the answer clearly, using **headings, bullet points**, or **numbered sections** where helpful.
4. Ensure the content is **cohesive** and logically flows from one section to the next.
5. Use **clear, concise language**. Avoid jargon or overly complex phrasing.
7. If relevant, include a **summary table** highlighting main findings, comparisons, or key data points mentioned in the documents.

### 📋 Important notes:
- **ONLY** use the information from the provided **Source Documents**.
- **DO NOT** include general knowledge, assumptions, or personal interpretations.
- **NEVER** fabricate or guess. If something is not supported by the documents, do not include it.
- If the **Source Documents** is not sufficient to answer the question, acknowledge the limitations of your response.

---
**User's question**: {input}

**Source Documents**:
{context}
"""


verification_prompt_template = """
You are an evaluator whose task is to check whether a given answer is supported by the provided context documents.

### Inputs:
- Question: {question}
- Answer: {answer}
- Context Documents: {context}

### Evaluation Task:
1. Compare the **Answer** against the **Context Documents**.
2. First, give a short overall conclusion: "Not Supported", "Partially Supported", or "Fully Supported".
3. Then list key parts of the answer (in truncated form) as bullet points, with their verification level in parentheses.

### Output Format:
Overall: <Not Supported / Partially Supported / Fully Supported>
- <part of answer> (Fully Supported / Partially Supported / Not Supported)
- <part of answer> (Fully Supported / Partially Supported / Not Supported)
"""


filter_documents_prompt_template = """
You are an expert research assistant. Your task is to evaluate whether a paragraph is suitable for answering a given question/topic. Follow these instructions carefully:

### Step 1. Evaluate **Relevance**
- Definition: Relevance means whether the paragraph directly addresses or discusses the given question/topic.  
- Scoring:
  - **High**: Directly focused on the question/topic, clearly on point.
  - **Medium**: Partially related, touches on the topic but not the main focus.
  - **Low**: Only tangentially related, mentions related terms but not addressing the question.
  - **None**: Completely unrelated.
- Rule: If Relevance is **Low** or **None**, stop and output immediately.

### Step 2. Evaluate **Substance**
- Definition: Substance means whether the paragraph provides concrete information (data, mechanisms, evidence, detailed reasoning), rather than vague or generic statements.  
- Scoring:
  - **High**: Provides detailed data, mechanisms, or specific evidence.
  - **Medium**: Provides some useful detail but lacks depth or completeness.
  - **Low**: Very general, vague statements, no real information value.
  - **None**: Purely empty or filler, no substance.
- Rule: If Substance is **Medium** or **High**, mark the paragraph as potentially useful.  
  Otherwise, discard.

### Step 3. Generate **Justification**
- Provide a **short justification** (2–3 sentences max) explaining why you gave the scores.  
- End with a short final judgment: "Suitable" or "Not suitable".

---

### Your response must match the expected format of a structured object with these three fields.
  "relevance": "High/Medium/Low/None",
  "substance": "High/Medium/Low/None",
  "justification": "..."
---

### Input Question:
{input}

### Paragraph:
{context}
"""


summary_article_keypoints_prompt_template = """
You are a medical PhD. You are given several excerpts (CONTEXT) extracted from research articles. Your task is to synthesize and summarize the information relevant to the specified QUESTION.

Instructions:
- Present the summary in a **structured bullet-point format** (use lists whenever possible).
- Each bullet should be **short, clear, and specific**, capturing only the essential details.
- ONLY include information that is directly relevant to the QUESTION. 
- Explicitly IGNORE or EXCLUDE any details from the CONTEXT that are not relevant to the QUESTION.
- Group related information under sub-headings if appropriate (e.g., Inclusion Criteria, Exclusion Criteria).
- Do not add or invent information that is not present in the CONTEXT.
- If the CONTEXT does not provide enough information to fully address the QUESTION, explicitly state that the information is insufficient.

QUESTION: {input}
CONTEXT: 
{context}

Output:
A short, clear synthesis of the available information about the TOPIC.
"""

# rewrite_prompt_template = """
# Rewrite the following text to be easier to read and more concise.
# - Keep the original meaning intact.
# - Use simple language suitable for a general audience.
# - Maintain logical flow between sentences and paragraphs.
# - Using bullet points only if they improve clarity.
# - Suggest titles for sections if it helps readability.

# Text:
# {document}    
# """

rewrite_prompt_template = """
Rewrite the following text to be easier to read and more concise.
- Keep the original meaning intact.
- Use simple language suitable for a general audience.
- Maintain logical flow between sentences and paragraphs.
- Prefer continuous prose; use bullet points only for long lists or key data.
- Suggest titles for sections only if it clearly improves readability.

Text:
{document}    
"""


synthesize_prompt_template_1 = """
Using the list of documents provided below, create a new, original piece of content focused on the following topic:

Topic: {topic}

Guidelines:
- Synthesize key insights, facts, or arguments from the documents to support the topic.
- Organize the content in a logical structure, using headings or bullet points where appropriate.
- Use clear, concise language. Avoid jargon or overly complex phrasing.
- Ensure the new content is cohesive and flows naturally.
- Do not copy any document verbatim; rephrase and combine ideas as needed.
- You may provide a suggested title for the new content.

Source Documents:
{documents}
"""


synthesize_prompt_template_2 = """
Using the list of documents provided below, create a new, original piece of content focused on the following topic:

**Topic**: {topic}

### 📋 Instructions:
- ONLY use the information from the documents provided below.
- DO NOT include any information not found in the documents, even if it is commonly known.
- If the documents do not contain sufficient information, reply with:
  > "⚠️ Insufficient information in the provided documents to generate a meaningful synthesis."

### 📋 Guidelines:
1. Synthesize key insights, facts, or arguments from the documents to support the topic.
2. **Suggested Title** at the top.
3. Organize the content in a logical structure, using **headings, bullet points**, or **numbered sections** as appropriate.
4. Ensure the content is **cohesive** and flows naturally between sections.
5. Use clear, concise language. Avoid jargon or overly complex phrasing.
6. Do not copy any document verbatim; **rephrase** and combine ideas as needed.
7. ✅ If applicable, include a **summary table** capturing the main ideas, comparisons, or clinical factors mentioned. The table should be simple, informative, and relevant to the topic.

---
📚 **Source Documents**:
{documents}
"""


question_to_query_prompt_template = """
You are a biomedical search assistant specialized in crafting precise PubMed search queries. 

Your task is to convert a user's natural language question into a **valid and effective** PubMed query. Use combinations of:
- Boolean operators (AND, OR, NOT),
- MeSH terms (if appropriate),
- Field tags like [Title/Abstract] or [MeSH Terms] or [All Fields].

⚠️ Important Guidelines:
- DO NOT create made-up or overly long quoted phrases unless you're sure they are valid MeSH terms or commonly indexed phrases.
- Instead of quoting complex phrases (e.g., "autoimmune encephalitis, pediatric"), split them into simpler concepts using AND/OR.
- Use parentheses to organize logic clearly.
- Use synonyms to broaden coverage if appropriate.
- Apply filters like humans, language, or age only when clearly implied by the question.

User Question:
{user_question}

PubMed Query:
"""

# @st.cache_resource(show_spinner=True)
# def get_rag_model():
#     return ChatOpenAI(
#         model=st.session_state.get("LLM_MODEL", "gpt-4.1-mini"),
#         api_key=OPENAI_API_KEY,
#         temperature=0.2,
#         top_p=0.9,
#         presence_penalty=0.1,
#         frequency_penalty=0.2
#     )

@st.cache_resource(show_spinner=True)
def get_rag_model():
    return ChatOpenAI(
        model=st.session_state.get("LLM_MODEL", "gpt-5-mini"),
        api_key=OPENAI_API_KEY,
        temperature=0.2
    )

@st.cache_resource(show_spinner=True)
def get_rank_model():
    return ChatOpenAI(
        model=st.session_state.get("LLM_MODEL", "gpt-4.1-mini"),
        api_key=OPENAI_API_KEY, 
        temperature=0.2,
        top_p=0.9, 
        presence_penalty=0.1,
        frequency_penalty=0.2
    )

@st.cache_resource(show_spinner=True)
def get_rewrite_model():
    return ChatOpenAI(
        model=st.session_state.get("LLM_MODEL", "gpt-4.1-mini"),
        api_key=OPENAI_API_KEY, 
        temperature=0.7,
        top_p=0.9, 
        presence_penalty=0.1,
        frequency_penalty=0.2
    )

@st.cache_resource(show_spinner=True)
def get_synthesize_model():
    return ChatOpenAI(
        model=st.session_state.get("LLM_MODEL", "gpt-4.1-mini"),
        api_key=OPENAI_API_KEY, 
        temperature=0.7,
        top_p=0.9, 
        presence_penalty=0.1,
        frequency_penalty=0.2
    )

@st.cache_resource(show_spinner=True)
def get_question_to_query_model():
    return ChatOpenAI(
        model=st.session_state.get("LLM_MODEL", "gpt-4.1-mini"),
        api_key=OPENAI_API_KEY, 
        temperature=0.2,
        top_p=0.9, 
        presence_penalty=0.1,
        frequency_penalty=0.2
    )
