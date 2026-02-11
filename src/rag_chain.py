from langchain_groq import ChatGroq
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate, PromptTemplate
from src.config import GROQ_API_KEY, GROQ_MODEL_NAME, TOP_K, SYSTEM_PROMPT, CONDENSE_QUESTION_PROMPT, RELATED_QUESTIONS_PROMPT
from src.vector_store import get_vector_store


def get_llm() -> ChatGroq:
    """Initialize Groq LLM."""
    return ChatGroq(
        groq_api_key=GROQ_API_KEY,
        model_name=GROQ_MODEL_NAME,
        temperature=0.3,
        max_tokens=1024,
        streaming=True,
    )


def get_rag_chain():
    """Build the full RAG chain with conversation memory."""
    # Get components
    llm = get_llm()
    vector_store = get_vector_store()
    retriever = vector_store.as_retriever(search_kwargs={"k": TOP_K})

    # Conversation memory
    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True,
        output_key="answer"
    )

    # Prompt template (Answer Generation)
    prompt = ChatPromptTemplate.from_messages([
        SystemMessagePromptTemplate.from_template(SYSTEM_PROMPT),
        HumanMessagePromptTemplate.from_template("{question}")
    ])

    # Condense Question Prompt (History Rewriting)
    condense_question_prompt = PromptTemplate.from_template(CONDENSE_QUESTION_PROMPT)

    # Build chain
    # Run the chain
    # We add a small wrapper to print retrieved docs if needed
    # (Actually we can just look at source_documents if we handle it in app.py)
    # But for quick debug, let's print here
    
    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        combine_docs_chain_kwargs={"prompt": prompt},
        condense_question_prompt=condense_question_prompt,
        return_source_documents=True,
        verbose=False
    )

    return chain


async def get_related_questions(answer: str) -> list[str]:
    """Generate 3 related questions based on the answer."""
    llm = get_llm()
    prompt = PromptTemplate.from_template(RELATED_QUESTIONS_PROMPT)
    chain = prompt | llm
    
    try:
        response = await chain.ainvoke({"answer": answer})
        content = response.content.strip()
        questions = [q.strip() for q in content.split("\n") if q.strip()]
        return questions[:3]  # Return top 3
    except Exception as e:
        print(f"Error generating related questions: {e}")
        return []
