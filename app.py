import chainlit as cl
from src.rag_chain import get_rag_chain, get_related_questions


@cl.on_chat_start
async def start():
    """Initialize the RAG chain when a new chat session starts."""
    # Send a loading message
    msg = cl.Message(content="🔄 Memuat sistem... Mohon tunggu sebentar.")
    await msg.send()

    try:
        # Initialize RAG chain
        chain = get_rag_chain()

        # Store chain in user session
        cl.user_session.set("chain", chain)

        # Update the loading message
        msg.content = "✅ Sistem siap! Silakan tanyakan apa saja tentang Richard. 😊\n\n**Contoh pertanyaan:**\n- Apa pengalaman kerja Richard?\n- Apa skill teknis yang dimiliki Richard?\n- Apa pendidikan terakhir Richard?"
        await msg.update()

    except FileNotFoundError as e:
        msg.content = f"❌ Error: {str(e)}"
        await msg.update()
    except Exception as e:
        msg.content = f"❌ Terjadi kesalahan saat memuat sistem: {str(e)}"
        await msg.update()


@cl.on_message
async def main(message: cl.Message):
    """Process user messages through the RAG chain."""
    chain = cl.user_session.get("chain")

    if chain is None:
        await cl.Message(
            content="⚠️ Sistem belum siap. Silakan refresh halaman."
        ).send()
        return

    # Use Chainlit's async callback handler for streaming
    cb = cl.AsyncLangchainCallbackHandler(
        stream_final_answer=True,
        answer_prefix_tokens=["FINAL", "ANSWER"]
    )

    try:
        # Run the RAG chain with callbacks
        res = await chain.ainvoke(
            {"question": message.content},
            config={"callbacks": [cb]}
        )

        # DEBUG: Print sources to console
        source_docs = res.get("source_documents", [])
        print(f"\n[DEBUG] Question: {message.content}")
        print(f"[DEBUG] Retrieved {len(source_docs)} documents:")
        import os
        for i, doc in enumerate(source_docs):
            src = doc.metadata.get('source', 'unknown')
            print(f"  - Doc {i+1} from {os.path.basename(src)}: {doc.page_content[:100].replace(chr(10), ' ')}...")
        
        answer = res.get("answer")
        
        # Fallback: If streaming didn't produce a final message, send it manually
        if not cb.has_streamed_final_answer:
            await cl.Message(content=answer).send()
        
        # --- Generate and Display Related Questions (DISABLED TEMPORARILY) ---
        # if answer:
        #     questions = await get_related_questions(answer)
        #     if questions:
        #         # Store questions in session to retrieve in callback
        #         cl.user_session.set("related_questions", questions)
        #         
        #         actions = [
        #             cl.Action(name="related_question", value=str(i), label=q)
        #             for i, q in enumerate(questions)
        #         ]
        #         await cl.Message(content="💡 *Saran pertanyaan:*", actions=actions).send()
            
    except Exception as e:
        await cl.Message(content=f"❌ Error: {str(e)}").send()


@cl.action_callback("related_question")
async def on_action(action: cl.Action):
    """Handle clicking on a related question."""
    questions = cl.user_session.get("related_questions")
    
    try:
        idx = int(action.value)
        if questions and 0 <= idx < len(questions):
            question_text = questions[idx]
            
            # Simulate user message
            await cl.Message(content=question_text, author="User").send()
            
            # Process the question
            message = cl.Message(content=question_text)
            await main(message)
            
    except ValueError:
        await cl.Message(content="❌ Error: Invalid action value").send()
    except Exception as e:
        await cl.Message(content=f"❌ Error processing action: {str(e)}").send()
