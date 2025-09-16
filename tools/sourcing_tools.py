# main_agent.py
"""
HR Resource Procurement AI Agent - Main orchestrator
"""

from langchain.agents import AgentExecutor, create_openai_functions_agent
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.schema import HumanMessage, SystemMessage
from langchain.memory import ConversationBufferWindowMemory
from langchain_openai import ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from typing import Dict, List, Optional, Any
import json
import logging
from datetime import datetime

from tools.sourcing_tools import VendorSourcingTool, CandidateSourcingTool
from tools.compliance_tools import ContractAnalysisTool, ComplianceCheckTool
from tools.workflow_tools import ApprovalWorkflowTool, NotificationTool
from tools.forecasting_tools import DemandForecastingTool, RiskAnalysisTool
from tools.knowledge_tools import DocumentRetrievalTool, HRISIntegrationTool
from models.request_models import ResourceRequest, VendorProfile, ComplianceCheck
from utils.database import DatabaseManager
from utils.notifications import NotificationManager

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class HRResourceProcurementAgent:
    """
    Main HR Resource Procurement AI Agent using LangChain
    """
    
    def __init__(self, openai_api_key: str, vector_store_path: str = "./vector_store"):
        self.openai_api_key = openai_api_key
        self.llm = ChatOpenAI(
            model="gpt-4-turbo-preview",
            temperature=0.1,
            api_key=openai_api_key
        )
        
        # Initialize embeddings and vector store
        self.embeddings = OpenAIEmbeddings(api_key=openai_api_key)
        try:
            self.vector_store = FAISS.load_local(vector_store_path, self.embeddings)
        except:
            # Create new vector store if none exists
            from langchain.docstore.document import Document
            docs = [Document(page_content="Initial HR knowledge base", metadata={"source": "init"})]
            self.vector_store = FAISS.from_documents(docs, self.embeddings)
            self.vector_store.save_local(vector_store_path)
        
        # Initialize tools
        self.tools = self._initialize_tools()
        
        # Initialize memory
        self.memory = ConversationBufferWindowMemory(
            memory_key="chat_history",
            return_messages=True,
            k=10
        )
        
        # Initialize database and notification managers
        self.db_manager = DatabaseManager()
        self.notification_manager = NotificationManager()
        
        # Create the agent
        self.agent = self._create_agent()
        
    def _initialize_tools(self) -> List:
        """Initialize all tools for the agent"""
        return [
            VendorSourcingTool(self.vector_store),
            CandidateSourcingTool(self.vector_store),
            ContractAnalysisTool(self.llm),
            ComplianceCheckTool(),
            ApprovalWorkflowTool(self.notification_manager),
            NotificationTool(self.notification_manager),
            DemandForecastingTool(self.db_manager),
            RiskAnalysisTool(self.db_manager),
            DocumentRetrievalTool(self.vector_store),
            HRISIntegrationTool()
        ]
    
    def _create_agent(self):
        """Create the main LangChain agent"""
        prompt = ChatPromptTemplate.from_messages([
            SystemMessage(content="""
            You are an expert HR Resource Procurement AI Agent. Your role is to help HR teams with:
            
            1. Resource Request Management - Parse and prioritize HR requests
            2. Vendor & Candidate Sourcing - Find the best vendors and candidates
            3. Procurement Workflow Automation - Handle approvals and workflows
            4. Contract & Compliance Handling - Analyze contracts and ensure compliance
            5. Forecasting & Insights - Predict needs and identify risks
            6. Knowledge Retrieval - Answer questions from HR documents and policies
            
            Always be professional, thorough, and provide actionable insights. When handling requests:
            - Parse natural language requests into structured formats
            - Prioritize based on urgency, budget, and business needs
            - Use appropriate tools to gather information and take actions
            - Provide clear recommendations with reasoning
            - Track and follow up on ongoing processes
            
            Available tools: {tool_names}
            """),
            MessagesPlaceholder(variable_name="chat_history"),
            HumanMessage(content="{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad")
        ])
        
        agent = create_openai_functions_agent(
            llm=self.llm,
            tools=self.tools,
            prompt=prompt
        )
        
        return AgentExecutor(
            agent=agent,
            tools=self.tools,
            memory=self.memory,
            verbose=True,
            handle_parsing_errors=True,
            max_iterations=5
        )
    
    def process_request(self, request_text: str) -> Dict[str, Any]:
        """
        Process an HR resource request
        """
        try:
            # Log the request
            logger.info(f"Processing HR request: {request_text}")
            
            # Parse the request using the agent
            response = self.agent.invoke({
                "input": f"""
                Please process this HR resource request: "{request_text}"
                
                Steps to follow:
                1. Parse and understand the request
                2. Determine what type of procurement is needed
                3. Check for any immediate compliance or budget concerns
                4. Provide initial recommendations or next steps
                5. If this is a sourcing request, search for suitable vendors/candidates
                """
            })
            
            # Structure the response
            result = {
                "request_id": self._generate_request_id(),
                "timestamp": datetime.now().isoformat(),
                "original_request": request_text,
                "parsed_response": response.get("output", ""),
                "status": "processed",
                "next_steps": self._extract_next_steps(response.get("output", ""))
            }
            
            # Save to database
            self.db_manager.save_request(result)
            
            return result
            
        except Exception as e:
            logger.error(f"Error processing request: {str(e)}")
            return {
                "error": str(e),
                "status": "error",
                "timestamp": datetime.now().isoformat()
            }
    
    def get_vendor_recommendations(self, requirements: Dict[str, Any]) -> List[VendorProfile]:
        """
        Get vendor recommendations based on requirements
        """
        try:
            vendor_tool = next(tool for tool in self.tools if isinstance(tool, VendorSourcingTool))
            recommendations = vendor_tool.run(json.dumps(requirements))
            return json.loads(recommendations) if isinstance(recommendations, str) else recommendations
        except Exception as e:
            logger.error(f"Error getting vendor recommendations: {str(e)}")
            return []
    
    def analyze_contract(self, contract_text: str) -> Dict[str, Any]:
        """
        Analyze a contract for key terms and compliance
        """
        try:
            contract_tool = next(tool for tool in self.tools if isinstance(tool, ContractAnalysisTool))
            analysis = contract_tool.run(contract_text)
            return json.loads(analysis) if isinstance(analysis, str) else analysis
        except Exception as e:
            logger.error(f"Error analyzing contract: {str(e)}")
            return {"error": str(e)}
    
    def forecast_demand(self, timeframe_months: int = 6) -> Dict[str, Any]:
        """
        Forecast resource demand
        """
        try:
            forecast_tool = next(tool for tool in self.tools if isinstance(tool, DemandForecastingTool))
            forecast = forecast_tool.run(str(timeframe_months))
            return json.loads(forecast) if isinstance(forecast, str) else forecast
        except Exception as e:
            logger.error(f"Error forecasting demand: {str(e)}")
            return {"error": str(e)}
    
    def search_knowledge_base(self, query: str) -> List[Dict[str, Any]]:
        """
        Search the knowledge base for relevant information
        """
        try:
            retrieval_tool = next(tool for tool in self.tools if isinstance(tool, DocumentRetrievalTool))
            results = retrieval_tool.run(query)
            return json.loads(results) if isinstance(results, str) else results
        except Exception as e:
            logger.error(f"Error searching knowledge base: {str(e)}")
            return []
    
    def _generate_request_id(self) -> str:
        """Generate a unique request ID"""
        return f"REQ-{datetime.now().strftime('%Y%m%d%H%M%S')}"
    
    def _extract_next_steps(self, response: str) -> List[str]:
        """Extract next steps from the agent response"""
        # Simple extraction - in practice, you might use more sophisticated NLP
        lines = response.split('\n')
        next_steps = []
        for line in lines:
            if 'next step' in line.lower() or 'action' in line.lower():
                next_steps.append(line.strip())
        return next_steps if next_steps else ["Review agent response for recommendations"]

# Example usage
if __name__ == "__main__":
    import os
    
    # Initialize the agent
    agent = HRResourceProcurementAgent(
        openai_api_key=os.getenv("OPENAI_API_KEY", "your-api-key-here")
    )
    
    # Example requests
    test_requests = [
        "We need 5 software engineers in Q1 with Python and React skills, budget is $400k",
        "Find me the best vendor for cloud infrastructure staffing under $50/hour",
        "Analyze the contract from TechStaff Solutions and check for compliance issues",
        "What are our hiring trends for the next 6 months?"
    ]
    
    for request in test_requests:
        print(f"\n{'='*50}")
        print(f"Request: {request}")
        print(f"{'='*50}")
        
        result = agent.process_request(request)
        print(f"Response: {result.get('parsed_response', result)}")