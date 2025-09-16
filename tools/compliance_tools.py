# tools/compliance_tools.py
"""
Compliance and contract analysis tools
"""

from langchain.tools import BaseTool
from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage, SystemMessage
from typing import Dict, List, Any, Optional
import json
import re
from datetime import datetime, timedelta
import logging

logger = logging.getLogger(__name__)

class ContractAnalysisTool(BaseTool):
    """Tool for analyzing contracts and extracting key terms"""
    
    name = "contract_analysis"
    description = """
    Analyze contracts to extract key terms, identify risks, and check compliance.
    Input should be the full contract text as a string.
    Returns structured analysis including terms, risks, and recommendations.
    """
    
    def __init__(self, llm: ChatOpenAI):
        super().__init__()
        self.llm = llm
    
    def _run(self, contract_text: str) -> str:
        """Analyze contract text and extract key information"""
        try:
            analysis_prompt = """
            You are a legal contract analyst specializing in HR and staffing contracts.
            Analyze the following contract and extract:

            1. KEY TERMS:
               - Contract duration and dates
               - Payment terms and rates
               - Scope of work/services
               - Termination clauses
               - Liability and insurance requirements
               - Intellectual property rights
               - Confidentiality requirements

            2. COMPLIANCE REQUIREMENTS:
               - Required certifications
               - Background check requirements
               - Data protection/privacy requirements
               - Industry-specific compliance (SOX, HIPAA, etc.)
               - Worker classification (contractor vs employee)

            3. RISK ASSESSMENT:
               - High-risk clauses
               - Missing standard protections
               - Unusual or concerning terms
               - Financial risks

            4. RECOMMENDATIONS:
               - Suggested modifications
               - Missing clauses to add
               - Risk mitigation strategies

            Format your response as a JSON object with the above categories.
            
            Contract text:
            {contract_text}
            """
            
            messages = [
                SystemMessage(content="You are an expert legal contract analyst."),
                HumanMessage(content=analysis_prompt.format(contract_text=contract_text))
            ]
            
            response = self.llm.invoke(messages)
            
            # Try to parse as JSON, fallback to structured text if needed
            try:
                # Extract JSON from response if it's wrapped in text
                json_match = re.search(r'\{.*\}', response.content, re.DOTALL)
                if json_match:
                    analysis = json.loads(json_match.group())
                else:
                    # Create structured response from text
                    analysis = self._parse_text_analysis(response.content)
                
                # Add metadata
                analysis["analysis_timestamp"] = datetime.now().isoformat()
                analysis["contract_length"] = len(contract_text)
                analysis["analysis_confidence"] = self._calculate_confidence(contract_text)
                
                return json.dumps(analysis, indent=2)
                
            except json.JSONDecodeError:
                # Fallback to text analysis
                return json.dumps({
                    "raw_analysis": response.content,
                    "analysis_timestamp": datetime.now().isoformat(),
                    "status": "text_analysis_only"
                })
                
        except Exception as e:
            logger.error(f"Error in contract analysis: {str(e)}")
            return json.dumps({"error": str(e)})
    
    def _parse_text_analysis(self, analysis_text: str) -> Dict[str, Any]:
        """Parse text analysis into structured format"""
        sections = {
            "key_terms": [],
            "compliance_requirements": [],
            "risk_assessment": [],
            "recommendations": []
        }
        
        current_section = None
        lines = analysis_text.split('\n')
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
                
            # Identify section headers
            line_lower = line.lower()
            if 'key terms' in line_lower:
                current_section = 'key_terms'
            elif 'compliance' in line_lower:
                current_section = 'compliance_requirements'
            elif 'risk' in line_lower:
                current_section = 'risk_assessment'
            elif 'recommendation' in line_lower:
                current_section = 'recommendations'
            elif current_section and (line.startswith('-') or line.startswith('•') or line.startswith('*')):
                # Remove bullet point and add to current section
                clean_line = line[1:].strip()
                if clean_line:
                    sections[current_section].append(clean_line)
            elif current_section and line and not any(keyword in line_lower for keyword in ['key terms', 'compliance', 'risk', 'recommendation']):
                # Add non-bullet items to current section if they seem relevant
                sections[current_section].append(line)
        
        return sections
    
    def _calculate_confidence(self, contract_text: str) -> float:
        """Calculate confidence score based on contract completeness"""
        confidence_score = 0.5  # Base score
        
        # Check for key contract elements
        key_indicators = [
            'payment', 'term', 'duration', 'termination', 'liability',
            'confidential', 'intellectual property', 'scope', 'deliverable',
            'party', 'agreement', 'contract', 'service', 'work'
        ]
        
        text_lower = contract_text.lower()
        found_indicators = sum(1 for indicator in key_indicators if indicator in text_lower)
        
        # Increase confidence based on found indicators
        confidence_score += (found_indicators / len(key_indicators)) * 0.4
        
        # Penalize very short contracts
        if len(contract_text) < 500:
            confidence_score -= 0.2
        elif len(contract_text) > 2000:
            confidence_score += 0.1
        
        return min(max(confidence_score, 0.0), 1.0)


class ComplianceCheckTool(BaseTool):
    """Tool for checking compliance requirements and regulations"""
    
    name = "compliance_check"
    description = """
    Check compliance requirements for specific industries, roles, or regulations.
    Input should be a dictionary with keys: 'industry', 'role', 'location', 'regulations'.
    Returns compliance checklist and requirements.
    """
    
    def __init__(self, llm: ChatOpenAI):
        super().__init__()
        self.llm = llm
    
    def _run(self, compliance_request: str) -> str:
        """Check compliance requirements based on input parameters"""
        try:
            # Parse input - expect JSON string or plain text
            if compliance_request.startswith('{'):
                request_data = json.loads(compliance_request)
            else:
                # Parse from text format
                request_data = self._parse_compliance_request(compliance_request)
            
            compliance_prompt = """
            You are a compliance expert specializing in employment law and industry regulations.
            Based on the following parameters, provide a comprehensive compliance checklist:

            Industry: {industry}
            Role/Position: {role}
            Location: {location}
            Specific Regulations: {regulations}

            Please provide:

            1. REGULATORY REQUIREMENTS:
               - Federal regulations applicable
               - State/local requirements
               - Industry-specific compliance
               - Licensing requirements

            2. DOCUMENTATION NEEDED:
               - Required forms and paperwork
               - Certification requirements
               - Background check levels
               - Training documentation

            3. ONGOING COMPLIANCE:
               - Regular reporting requirements
               - Renewal schedules
               - Monitoring obligations
               - Record keeping requirements

            4. RISK FACTORS:
               - High-risk compliance areas
               - Common violations
               - Penalty structures
               - Audit triggers

            Format as a structured JSON response.
            """
            
            messages = [
                SystemMessage(content="You are an expert compliance and regulatory advisor."),
                HumanMessage(content=compliance_prompt.format(
                    industry=request_data.get('industry', 'General'),
                    role=request_data.get('role', 'General'),
                    location=request_data.get('location', 'United States'),
                    regulations=request_data.get('regulations', 'Standard employment law')
                ))
            ]
            
            response = self.llm.invoke(messages)
            
            # Parse response
            try:
                json_match = re.search(r'\{.*\}', response.content, re.DOTALL)
                if json_match:
                    compliance_data = json.loads(json_match.group())
                else:
                    compliance_data = self._parse_compliance_response(response.content)
                
                # Add metadata
                compliance_data["check_timestamp"] = datetime.now().isoformat()
                compliance_data["parameters"] = request_data
                compliance_data["next_review_date"] = (datetime.now() + timedelta(days=90)).isoformat()
                
                return json.dumps(compliance_data, indent=2)
                
            except json.JSONDecodeError:
                return json.dumps({
                    "raw_compliance_info": response.content,
                    "check_timestamp": datetime.now().isoformat(),
                    "parameters": request_data
                })
                
        except Exception as e:
            logger.error(f"Error in compliance check: {str(e)}")
            return json.dumps({"error": str(e)})
    
    def _parse_compliance_request(self, request_text: str) -> Dict[str, str]:
        """Parse compliance request from text"""
        request_data = {}
        
        # Common patterns to extract information
        patterns = {
            'industry': r'industry[:\s]+([^\n,]+)',
            'role': r'(?:role|position)[:\s]+([^\n,]+)',
            'location': r'location[:\s]+([^\n,]+)',
            'regulations': r'regulations?[:\s]+([^\n,]+)'
        }
        
        text_lower = request_text.lower()
        for key, pattern in patterns.items():
            match = re.search(pattern, text_lower, re.IGNORECASE)
            if match:
                request_data[key] = match.group(1).strip()
        
        return request_data
    
    def _parse_compliance_response(self, response_text: str) -> Dict[str, Any]:
        """Parse compliance response from text format"""
        sections = {
            "regulatory_requirements": [],
            "documentation_needed": [],
            "ongoing_compliance": [],
            "risk_factors": []
        }
        
        current_section = None
        lines = response_text.split('\n')
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            line_lower = line.lower()
            if 'regulatory' in line_lower and 'requirement' in line_lower:
                current_section = 'regulatory_requirements'
            elif 'documentation' in line_lower:
                current_section = 'documentation_needed'
            elif 'ongoing' in line_lower or 'compliance' in line_lower:
                current_section = 'ongoing_compliance'
            elif 'risk' in line_lower:
                current_section = 'risk_factors'
            elif current_section and (line.startswith('-') or line.startswith('•') or line.startswith('*')):
                clean_line = line[1:].strip()
                if clean_line:
                    sections[current_section].append(clean_line)
        
        return sections


class RiskAssessmentTool(BaseTool):
    """Tool for assessing legal and compliance risks"""
    
    name = "risk_assessment"
    description = """
    Assess legal and compliance risks for contracts, employment arrangements, or business decisions.
    Input should describe the situation or provide contract/agreement text.
    Returns risk analysis with severity levels and mitigation strategies.
    """
    
    def __init__(self, llm: ChatOpenAI):
        super().__init__()
        self.llm = llm
    
    def _run(self, risk_scenario: str) -> str:
        """Assess risks in the given scenario"""
        try:
            risk_prompt = """
            You are a legal risk assessment expert specializing in employment and business law.
            Analyze the following scenario for potential legal and compliance risks:

            Scenario: {scenario}

            Please provide:

            1. IDENTIFIED RISKS:
               - Legal risks with severity (High/Medium/Low)
               - Compliance risks
               - Financial risks
               - Operational risks
               - Reputational risks

            2. RISK ANALYSIS:
               - Likelihood of occurrence (High/Medium/Low)
               - Potential impact (High/Medium/Low)
               - Overall risk score (1-10)
               - Risk category (Legal, Financial, Operational, etc.)

            3. MITIGATION STRATEGIES:
               - Immediate actions needed
               - Long-term preventive measures
               - Documentation requirements
               - Policy changes recommended

            4. MONITORING REQUIREMENTS:
               - Key indicators to watch
               - Review frequency
               - Escalation procedures
               - Compliance checkpoints

            Format as JSON with risk levels clearly indicated.
            """
            
            messages = [
                SystemMessage(content="You are an expert legal and compliance risk assessor."),
                HumanMessage(content=risk_prompt.format(scenario=risk_scenario))
            ]
            
            response = self.llm.invoke(messages)
            
            try:
                json_match = re.search(r'\{.*\}', response.content, re.DOTALL)
                if json_match:
                    risk_data = json.loads(json_match.group())
                else:
                    risk_data = self._parse_risk_response(response.content)
                
                # Calculate overall risk metrics
                risk_data["assessment_summary"] = self._calculate_risk_summary(risk_data)
                risk_data["assessment_timestamp"] = datetime.now().isoformat()
                risk_data["scenario_analyzed"] = risk_scenario[:200] + "..." if len(risk_scenario) > 200 else risk_scenario
                
                return json.dumps(risk_data, indent=2)
                
            except json.JSONDecodeError:
                return json.dumps({
                    "raw_risk_analysis": response.content,
                    "assessment_timestamp": datetime.now().isoformat(),
                    "scenario": risk_scenario[:200] + "..." if len(risk_scenario) > 200 else risk_scenario
                })
                
        except Exception as e:
            logger.error(f"Error in risk assessment: {str(e)}")
            return json.dumps({"error": str(e)})
    
    def _parse_risk_response(self, response_text: str) -> Dict[str, Any]:
        """Parse risk assessment response from text"""
        sections = {
            "identified_risks": [],
            "risk_analysis": [],
            "mitigation_strategies": [],
            "monitoring_requirements": []
        }
        
        current_section = None
        lines = response_text.split('\n')
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            line_lower = line.lower()
            if 'identified risks' in line_lower or 'risk identification' in line_lower:
                current_section = 'identified_risks'
            elif 'risk analysis' in line_lower or 'analysis' in line_lower:
                current_section = 'risk_analysis'
            elif 'mitigation' in line_lower or 'strategy' in line_lower:
                current_section = 'mitigation_strategies'
            elif 'monitoring' in line_lower:
                current_section = 'monitoring_requirements'
            elif current_section and (line.startswith('-') or line.startswith('•') or line.startswith('*')):
                clean_line = line[1:].strip()
                if clean_line:
                    sections[current_section].append(clean_line)
        
        return sections
    
    def _calculate_risk_summary(self, risk_data: Dict[str, Any]) -> Dict[str, Any]:
        """Calculate overall risk summary metrics"""
        summary = {
            "total_risks_identified": 0,
            "high_severity_count": 0,
            "medium_severity_count": 0,
            "low_severity_count": 0,
            "overall_risk_level": "Medium",
            "priority_actions_needed": 0
        }
        
        # Count risks by analyzing the identified_risks section
        identified_risks = risk_data.get("identified_risks", [])
        summary["total_risks_identified"] = len(identified_risks)
        
        # Analyze severity levels (basic text analysis)
        for risk in identified_risks:
            risk_text = str(risk).lower()
            if 'high' in risk_text:
                summary["high_severity_count"] += 1
            elif 'medium' in risk_text:
                summary["medium_severity_count"] += 1
            elif 'low' in risk_text:
                summary["low_severity_count"] += 1
        
        # Determine overall risk level
        if summary["high_severity_count"] > 0:
            summary["overall_risk_level"] = "High"
        elif summary["medium_severity_count"] > 2:
            summary["overall_risk_level"] = "Medium-High"
        elif summary["total_risks_identified"] <= 2:
            summary["overall_risk_level"] = "Low"
        
        # Count priority actions
        mitigation_strategies = risk_data.get("mitigation_strategies", [])
        summary["priority_actions_needed"] = len([s for s in mitigation_strategies if 'immediate' in str(s).lower() or 'urgent' in str(s).lower()])
        
        return summary