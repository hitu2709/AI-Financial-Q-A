import streamlit as st
import requests

#page config
st.set_page_config(
    page_title="Financial Document Q&A",
    layout="wide"
)

#Title
st.title("Financial Document Q&A")
st.write("Ask questions about the financial document")

#User input
question=st.text_input("Enter your question here")

#button
if st.button("Ask AI"):
    if question:
        with st.spinner("Generating answer.."):
            try:
                reponse=requests.post("http://127.0.0.1:8000/ask", json={"question": question})
                data=reponse.json()
                if "answer" in data:
                    st.subheader("Answer:")
                    st.write(data["answer"])
                    st.subheader("Sources:")
                    for source in data["sources"]:
                        st.info(source)
                else:
                    st.error(f"Backend error: {data.get('detail', 'Unknown error')}")
            except requests.exceptions.ConnectionError:
                st.error("❌ Cannot connect to backend. Make sure the backend server is running on port 8000.")
            except Exception as e:
                st.error(f"❌ Unexpected error: {str(e)}")
