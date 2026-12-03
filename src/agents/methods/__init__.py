"""Experiment method registry."""

from src.agents.methods.baseline import BaselineMethod
from src.agents.methods.llm_agent import LlmAgentMethod
from src.agents.methods.llm_sam_agent import LlmSamMethod

METHODS = {method.method_id: method for method in (BaselineMethod, LlmAgentMethod, LlmSamMethod)}
