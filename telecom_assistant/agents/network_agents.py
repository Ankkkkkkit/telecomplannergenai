# AutoGen implementation for network troubleshooting
import autogen
from telecom_assistant.config.config import Config
import io
import sys

def run_network_troubleshooting(query: str):
    """
    Executes the network troubleshooting process using AutoGen agents.
    """
    config_list = [
        {
            "model": Config.OPENAI_MODEL_NAME,
            "api_key": Config.OPENAI_API_KEY,
        }
    ]

    llm_config = {"config_list": config_list, "cache_seed": 42}

    # Define Agents
    user_proxy = autogen.UserProxyAgent(
        name="User_Proxy",
        system_message="A human admin.",
        code_execution_config=False,  # Disable code execution to avoid issues
        human_input_mode="NEVER",
        max_consecutive_auto_reply=0
    )

    diagnostics_agent = autogen.AssistantAgent(
        name="Network_Diagnostics_Agent",
        system_message="You are a Network Diagnostics Agent. Your role is to check for known network issues and patterns. Analyze the user's reported symptoms and suggest potential network-side causes. Keep your response concise.",
        llm_config=llm_config,
    )

    router_agent = autogen.AssistantAgent(
        name="Router_Configuration_Agent",
        system_message="You are a Router Configuration Agent. Your role is to examine technical parameters related to the user's equipment. Suggest checks for router settings, signal strength, and hardware status. Keep your response concise.",
        llm_config=llm_config,
    )

    connectivity_agent = autogen.AssistantAgent(
        name="Connectivity_Specialist_Agent",
        system_message="You are a Connectivity Specialist. Synthesize the findings from other agents and prepare clear, actionable troubleshooting steps for the user. Provide a final summary with numbered steps. This should be the FINAL response to the user.",
        llm_config=llm_config,
    )

    # Create Group Chat
    groupchat = autogen.GroupChat(
        agents=[user_proxy, diagnostics_agent, router_agent, connectivity_agent],
        messages=[],
        max_round=6,  # Reduced to avoid too much back and forth
        speaker_selection_method="round_robin"
    )
    
    manager = autogen.GroupChatManager(groupchat=groupchat, llm_config=llm_config)

    # Start the conversation
    user_proxy.initiate_chat(
        manager,
        message=f"User reported issue: {query}. Please troubleshoot this network issue and provide actionable steps."
    )

    # Extract all messages and find the final comprehensive response
    all_responses = []
    for msg in groupchat.messages:
        if msg.get('content') and msg.get('name') != 'User_Proxy':
            all_responses.append(f"{msg.get('name', 'Agent')}: {msg['content']}")
    
    # Get the last message from Connectivity Specialist if available
    final_response = None
    for msg in reversed(groupchat.messages):
        if msg.get('name') == 'Connectivity_Specialist_Agent' and msg.get('content'):
            final_response = msg['content']
            break
    
    # If no Connectivity Specialist response, get the last non-empty message
    if not final_response:
        for msg in reversed(groupchat.messages):
            if msg.get('content') and msg.get('name') != 'User_Proxy':
                final_response = msg['content']
                break
    
    # If still no response, combine all agent responses
    if not final_response:
        final_response = "\n\n".join(all_responses) if all_responses else "Unable to generate troubleshooting steps."
    
    return final_response
