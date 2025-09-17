from setting import get_rag_model, rag_prompt_template_2
from langchain_core.prompts import PromptTemplate
from langchain.chains.retrieval import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain


model = get_rag_model()

# chọn ra từ kho lưu trữ 10 bài Doc liên quan nhất, sau đó áp dụng Weighted Reciprocal Rank Fusion (RRF) để chọn ra 5 tài liệu cuối cùng 
# Cơ chế của Weighted Reciprocal Rank Fusion (RRF): cân đối giữa dense + sparse retrieval
# lambda_mult = 1.0 → rely entirely on dense embedding similarity
# lambda_mult = 0.0 → rely entirely on keyword / sparse similarity
# lambda_mult = 0.6 → a mix (60% weight to dense similarity, 40% to sparse similarity)

rag_prompt = PromptTemplate(
    template=rag_prompt_template_2,
    input_variables=["input", "context"]
)

def generate_answer(question, vector_store):
    retriever = vector_store.as_retriever(
        search_type='mmr',
        search_kwargs={"k": 5, "top_k": 10, "lambda_mult": 0.6}
    )

    link_model_prompt = create_stuff_documents_chain(model, rag_prompt) 

    rag_chain = create_retrieval_chain(retriever, link_model_prompt)
    
    response = rag_chain.invoke({
        "input": question
    })
    return response

# lưu ý, nếu dùng create_stuff_documents_chain và create_retrieval_chain thì prompt phải có hai biến là input và context, không được là tên gọi khác

