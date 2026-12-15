"""Local Ollama LLM integration, Pydantic validation, RAG synthesis, and tool-calling agent."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from PIL import Image

from app.config import (
    CATEGORIES,
    CATEGORY_DEPARTMENT_MAP,
    ISSUE_DOMAIN_CATEGORY,
    ISSUE_DOMAIN_DEPARTMENT,
    OLLAMA_HOST,
    OLLAMA_MODEL,
)
from app.rag import ResolutionRAG
from app.schemas import (
    AgentChatResponse,
    ComplaintAnalysis,
    GuidelineMatch,
    ToolExecutionLog,
)
from app.tools import CivicAgentToolbox

logger = logging.getLogger(__name__)

VISION_MODEL_HINTS = ("vision", "llava", "moondream", "bakllava", "minicpm-v", "qwen2.5vl")

_CATEGORY_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    (
        "Garbage & Sanitation",
        (
            "garbage",
            "trash",
            "waste",
            "dump",
            "litter",
            "bin",
            "rubbish",
            "sanitation",
            "stink",
            "plastic",
            "spit",
            "sweeping",
        ),
    ),
    (
        "Roads & Potholes",
        (
            "pothole",
            "road",
            "asphalt",
            "pavement",
            "footpath",
            "sidewalk",
            "crater",
            "speed breaker",
            "culvert",
            "tar",
        ),
    ),
    (
        "Water & Drainage",
        (
            "water",
            "pipe",
            "leak",
            "drain",
            "sewage",
            "sewer",
            "manhole",
            "waterlogging",
            "flood",
            "gutter",
            "overflow",
        ),
    ),
    (
        "Streetlights & Electricity",
        (
            "streetlight",
            "street light",
            "lamp",
            "light",
            "pole",
            "wire",
            "cable",
            "electric",
            "transformer",
            "dark",
            "sparking",
        ),
    ),
    (
        "Traffic & Encroachment",
        (
            "traffic",
            "signal",
            "parking",
            "encroach",
            "illegal stall",
            "blocked",
            "abandoned vehicle",
            "signboard",
            "zebra crossing",
        ),
    ),
    (
        "Public Spaces & Parks",
        (
            "park",
            "tree",
            "branch",
            "bench",
            "playground",
            "vandal",
            "graffiti",
            "burning",
            "garden",
        ),
    ),
    (
        "Public Nuisance & Safety",
        (
            "noise",
            "loudspeaker",
            "construction",
            "stray",
            "dog",
            "pit",
            "excavation",
            "nuisance",
            "smoke",
        ),
    ),
]

_DOMAIN_KEYWORDS: dict[str, tuple[str, ...]] = {
    "roads_traffic_pedestrian": ("pothole", "road", "footpath", "sidewalk", "pedestrian", "zebra crossing", "crosswalk", "traffic signal", "road sign", "broken pavement", "accessible ramp", "kerb ramp", "encroachment on footpath"),
    "water_drainage": ("water supply", "no water", "water pipeline", "pipe leak", "water leak", "drain", "storm water", "stormwater", "waterlogging", "flood", "sewer", "sewage", "manhole", "drinking water", "low pressure", "water contamination"),
    "solid_waste_sanitation": ("garbage", "solid waste", "waste collection", "litter", "dumping", "rubbish", "dustbin", "waste bin", "sanitation", "sweeping", "segregation", "plastic waste", "overflowing bin", "street cleaning"),
    "air_environment": ("air pollution", "air quality", "smog", "dust pollution", "construction dust", "industrial emission", "vehicle emission", "smoke pollution", "open burning", "particulate matter", "pm2.5", "pm10", "polluting", "emissions"),
    "public_health_animals": ("stray dog", "street dog", "animal bite", "dog bite", "stray animal", "animal carcass", "animal welfare", "rabies", "mosquito", "vector", "public health", "animal birth control", "abc program"),
    "planning_building": ("illegal construction", "unauthorized construction", "building violation", "building permission", "building plan", "building bye-law", "building bylaw", "setback violation", "land use", "zoning", "unauthorized building", "structural alteration", "encroachment on public land"),
}


def _classify_issue_domain(text: str) -> str:
    normalized = re.sub(r"[^a-z0-9. ]+", " ", text.lower())
    matches = {domain: sum(normalized.count(term) * (2 if " " in term else 1) for term in terms)
               for domain, terms in _DOMAIN_KEYWORDS.items()}
    winner = max(matches, key=matches.get)
    # Require positive evidence; ties are conservatively routed to the assistance reply.
    best = matches[winner]
    if best == 0 or list(matches.values()).count(best) > 1:
        return "out_of_scope"
    return winner

_CRITICAL_KEYWORDS = (
    "live wire",
    "sparking",
    "electrified",
    "collapsed",
    "ambulance",
    "hospital",
    "main pipeline burst",
    "sewage near drinking",
    "uprooted tree",
    "signal down",
    "open manhole",
    "accident",
    "emergency",
    "danger",
)
_HIGH_KEYWORDS = (
    "overflow",
    "flooded",
    "waterlogging",
    "intersection",
    "school",
    "arterial",
    "deep pothole",
    "entire street dark",
    "toxic smoke",
    "blocked road",
    "urgent",
    "severe",
)
_LOW_KEYWORDS = (
    "minor",
    "faded",
    "routine",
    "small crack",
    "dim",
    "awareness",
    "repainting",
)


def _describe_image_metadata(image_path: str | None) -> str:
    if not image_path:
        return "No image attached."
    path = Path(image_path)
    if not path.exists():
        return f"Image path referenced: {path.name}"
    try:
        with Image.open(path) as img:
            return f"Attached image '{path.name}' ({img.format}, {img.width}x{img.height}px)."
    except Exception:
        return f"Attached image '{path.name}'."


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


class OllamaCivicEngine:
    """Handles local Ollama inference with strict Pydantic validation and deterministic fallback."""

    def __init__(
        self,
        host: str = OLLAMA_HOST,
        preferred_model: str = OLLAMA_MODEL,
    ) -> None:
        self.host = host
        self.preferred_model = preferred_model

    def _get_client(self):
        import ollama

        return ollama.Client(host=self.host, timeout=45.0)

    def list_available_models(self) -> list[str]:
        """Return available local Ollama model names, or empty list if unreachable."""
        try:
            client = self._get_client()
            response = client.list()
            models = getattr(response, "models", None)
            if models is None and isinstance(response, dict):
                models = response.get("models", [])
            names: list[str] = []
            for item in models or []:
                name = getattr(item, "model", None) or (
                    item.get("name") or item.get("model") if isinstance(item, dict) else None
                )
                if name:
                    names.append(str(name))
            return names
        except Exception as exc:
            logger.debug("Ollama unavailable at %s: %s", self.host, exc)
            return []

    def select_model(self, *, prefer_vision: bool = False) -> tuple[str | None, bool]:
        """Pick an installed Ollama model and indicate whether it supports vision."""
        available = self.list_available_models()
        if not available:
            return None, False

        if self.preferred_model:
            for name in available:
                if name == self.preferred_model or name.startswith(f"{self.preferred_model}:"):
                    is_vision = any(hint in name.lower() for hint in VISION_MODEL_HINTS)
                    return name, is_vision

        if prefer_vision:
            for name in available:
                if any(hint in name.lower() for hint in VISION_MODEL_HINTS):
                    return name, True

        first = available[0]
        is_vision = any(hint in first.lower() for hint in VISION_MODEL_HINTS)
        return first, is_vision

    @staticmethod
    def fallback_analyze(
        *,
        title: str,
        description: str,
        location: str,
        image_path: str | None = None,
        rag_context: str = "",
    ) -> ComplaintAnalysis:
        """Deterministic classifier validated through the ComplaintAnalysis Pydantic model."""
        combined = f"{title} {description} {location}".lower()
        domain = _classify_issue_domain(combined)
        best_category = ISSUE_DOMAIN_CATEGORY.get(domain, "Other")
        best_hits = sum(1 for term in _DOMAIN_KEYWORDS.get(domain, ()) if term in combined)

        if any(kw in combined for kw in _CRITICAL_KEYWORDS):
            priority = "Critical"
        elif any(kw in combined for kw in _HIGH_KEYWORDS):
            priority = "High"
        elif any(kw in combined for kw in _LOW_KEYWORDS):
            priority = "Low"
        else:
            priority = "Medium"

        department = ISSUE_DOMAIN_DEPARTMENT.get(domain, "CivicAssist General Help")
        summary_base = title.strip() or description.strip().splitlines()[0]
        if len(summary_base) > 160:
            summary_base = summary_base[:157].rstrip() + "..."

        if domain == "out_of_scope":
            action = "This appears outside the six municipal issue services. A CivicAssist assistant can offer general information."
            assistant_reply = (f"I understand you need help with: {description.strip()[:260]} "
                               "This portal handles roads and pedestrian facilities, water and drainage, waste and sanitation, air pollution, public health and animals, and building governance. I can offer general information, but this issue is not being registered as a municipal complaint.")
        else:
            action = f"Route to {department} for assessment using the applicable municipal guidelines."
            assistant_reply = ""
        if rag_context and "Matched Guideline:" in rag_context:
            first_guideline = rag_context.splitlines()[0].replace("Matched Guideline:", "").strip()
            action = f"Follow SOP '{first_guideline}' via {department} at {location.strip()}."

        image_note = _describe_image_metadata(image_path)
        reasoning = (
            f"Classified via deterministic keyword & SOP triage ({best_hits} domain matches). {image_note}"
        )

        return ComplaintAnalysis(
            category=best_category,  # type: ignore[arg-type]
            priority=priority,  # type: ignore[arg-type]
            summary=summary_base if len(summary_base) >= 5 else f"Civic issue at {location.strip()}",
            department=department,
            recommended_action=action,
            reasoning=reasoning[:480],
            issue_domain=domain,  # type: ignore[arg-type]
            assistant_reply=assistant_reply,
        )

    def analyze_complaint(
        self,
        *,
        title: str,
        description: str,
        location: str,
        image_path: str | None = None,
        rag_context: str = "",
    ) -> tuple[ComplaintAnalysis, str]:
        """Use local Ollama LLM to classify and summarize a complaint, validated by Pydantic."""
        model_name, is_vision = self.select_model(prefer_vision=bool(image_path))
        if not model_name:
            return (
                self.fallback_analyze(
                    title=title,
                    description=description,
                    location=location,
                    image_path=image_path,
                    rag_context=rag_context,
                ),
                "rule-fallback",
            )

        image_meta = _describe_image_metadata(image_path)
        prompt = (
            "You are a municipal civic issue triage AI. Analyze the citizen complaint and return ONLY "
            "valid JSON matching the required schema.\n\n"
            "Classify into exactly one issue_domain: roads_traffic_pedestrian, water_drainage, solid_waste_sanitation, air_environment, public_health_animals, planning_building, out_of_scope.\n"
            "Use out_of_scope when the issue does not concern these six municipal services; do not force-fit it.\n"
            "For out_of_scope, write assistant_reply as a short, friendly general answer to the user's actual message. Do not say a complaint was filed or present it as an official municipal answer. For in-scope issues, leave assistant_reply empty.\n"
            f"Allowed legacy categories: {list(CATEGORIES)}\n"
            "Allowed priorities: ['Low', 'Medium', 'High', 'Critical']\n"
            f"Title: {title or '(none)'}\n"
            f"Location: {location}\n"
            f"Description: {description}\n"
            f"Image info: {image_meta}\n"
            f"Relevant Municipal Guidelines:\n{rag_context or 'None'}\n"
        )

        message: dict[str, Any] = {"role": "user", "content": prompt}
        if is_vision and image_path and Path(image_path).exists():
            message["images"] = [str(image_path)]

        try:
            client = self._get_client()
            response = client.chat(
                model=model_name,
                messages=[message],
                format=ComplaintAnalysis.model_json_schema(),
                options={"temperature": 0.1},
            )
            content = response["message"]["content"]
            parsed = _extract_json_object(content)
            validated = ComplaintAnalysis.model_validate(parsed)
            deterministic_domain = _classify_issue_domain(f"{title} {description} {location}")
            if deterministic_domain != "out_of_scope":
                validated.issue_domain = deterministic_domain  # type: ignore[assignment]
            if validated.issue_domain != "out_of_scope":
                validated.category = ISSUE_DOMAIN_CATEGORY[validated.issue_domain]  # type: ignore[assignment,index]
                validated.department = ISSUE_DOMAIN_DEPARTMENT[validated.issue_domain]
                validated.assistant_reply = ""
            else:
                validated.category = "Other"
                validated.department = "CivicAssist General Help"
                if not validated.assistant_reply.strip():
                    validated.assistant_reply = f"I can offer general information about this: {description[:260]}. This portal registers municipal issues in six areas: roads and pedestrian access, water and drainage, waste and sanitation, air pollution, public health and animals, and building governance."
            return validated, f"ollama:{model_name}"
        except Exception as exc:
            logger.warning("Ollama triage failed (%s), using fallback: %s", model_name, exc)
            return (
                self.fallback_analyze(
                    title=title,
                    description=description,
                    location=location,
                    image_path=image_path,
                    rag_context=rag_context,
                ),
                "rule-fallback",
            )

    def answer_rag_query(
        self, query: str, matches: list[GuidelineMatch]
    ) -> tuple[str, bool]:
        """Synthesize an answer from retrieved municipal guideline chunks."""
        if not matches:
            return (
                "No relevant resolution guidelines were found in the knowledge base.",
                False,
            )

        model_name, _ = self.select_model(prefer_vision=False)
        if not model_name:
            return ResolutionRAG.format_guidance_summary(matches), False

        context_block = "\n\n".join(
            f"[{m.section} | score={m.score}]\n{m.content}" for m in matches
        )
        prompt = (
            "Answer the municipal officer or citizen's question strictly using the resolution guidelines below. "
            "Include responsible department, SLA, and numbered steps when available.\n\n"
            f"Question: {query}\n\nGuidelines:\n{context_block}"
        )
        try:
            client = self._get_client()
            response = client.chat(
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
                options={"temperature": 0.2},
            )
            return response["message"]["content"].strip(), True
        except Exception as exc:
            logger.warning("Ollama RAG synthesis failed, using extractive summary: %s", exc)
            return ResolutionRAG.format_guidance_summary(matches), False

    def run_agent_turn(
        self, message: str, toolbox: CivicAgentToolbox
    ) -> AgentChatResponse:
        """Execute an agent turn using Ollama tool calling, with deterministic tool fallback."""
        model_name, _ = self.select_model(prefer_vision=False)
        tool_logs: list[ToolExecutionLog] = []

        if model_name:
            try:
                client = self._get_client()
                messages: list[dict[str, Any]] = [
                    {
                        "role": "system",
                        "content": (
                            "You are CivicAssist AI, a municipal operations assistant. "
                            "Use the provided backend tools to search complaints, find similar issues, "
                            "check resolution guidelines (RAG), register complaints, or update complaint statuses. "
                            "Always state exact complaint IDs and tool results accurately."
                        ),
                    },
                    {"role": "user", "content": message},
                ]
                tools = toolbox.ollama_tools()

                for _ in range(5):
                    response = client.chat(
                        model=model_name,
                        messages=messages,
                        tools=tools,
                    )
                    assistant_msg = response["message"]
                    tool_calls = getattr(assistant_msg, "tool_calls", None)
                    if tool_calls is None and isinstance(assistant_msg, dict):
                        tool_calls = assistant_msg.get("tool_calls")

                    if not tool_calls:
                        reply = (
                            getattr(assistant_msg, "content", None)
                            or assistant_msg.get("content", "")
                        ).strip()
                        return AgentChatResponse(
                            reply=reply or "Completed.",
                            tool_calls=tool_logs,
                            used_llm=True,
                            model_used=model_name,
                        )

                    messages.append(
                        assistant_msg
                        if isinstance(assistant_msg, dict)
                        else assistant_msg.model_dump()
                    )

                    for tc in tool_calls:
                        fn = getattr(tc, "function", None) or tc["function"]
                        fn_name = getattr(fn, "name", None) or fn["name"]
                        fn_args = getattr(fn, "arguments", None) or fn.get("arguments", {})
                        result = toolbox.execute(fn_name, fn_args)
                        tool_logs.append(
                            ToolExecutionLog(
                                tool_name=fn_name,
                                arguments=fn_args if isinstance(fn_args, dict) else {},
                                result=result,
                            )
                        )
                        messages.append(
                            {
                                "role": "tool",
                                "content": json.dumps(result, default=str),
                            }
                        )
            except Exception as exc:
                logger.warning("Ollama agent loop failed (%s), using tool-routing fallback: %s", model_name, exc)

        return self._fallback_agent_turn(message, toolbox)

    @staticmethod
    def _fallback_agent_turn(
        message: str, toolbox: CivicAgentToolbox
    ) -> AgentChatResponse:
        """Deterministic intent router so Agent Tools work even without a pulled Ollama model."""
        lower = message.lower().strip()
        tool_logs: list[ToolExecutionLog] = []

        # 1. Status update intent: e.g. "mark CIV-1234ABCD as Resolved"
        id_match = re.search(r"\b(CIV-[A-Z0-9]{6,12})\b", message, re.IGNORECASE)
        status_match = re.search(
            r"\b(Open|In Progress|Pending Validation|Resolved|Rejected)\b",
            message,
            re.IGNORECASE,
        )
        if id_match and status_match and any(
            w in lower for w in ("update", "mark", "set", "change", "close", "resolve")
        ):
            cid = id_match.group(1).upper()
            raw_status = status_match.group(1).lower()
            canonical = {
                "open": "Open",
                "in progress": "In Progress",
                "pending validation": "Pending Validation",
                "resolved": "Resolved",
                "rejected": "Rejected",
            }[raw_status]
            args = {"complaint_id": cid, "status": canonical}
            res = toolbox.execute("update_complaint_status", args)
            tool_logs.append(
                ToolExecutionLog(
                    tool_name="update_complaint_status", arguments=args, result=res
                )
            )
            if "error" in res:
                reply = res["error"]
            else:
                reply = f"Updated complaint **{res['id']}** to status **{res['status']}**."
            return AgentChatResponse(
                reply=reply, tool_calls=tool_logs, used_llm=False, model_used="tool-router"
            )

        # 2. Register complaint intent: e.g. "register/report ... at <location>"
        if any(w in lower for w in ("register", "report", "file", "log complaint")):
            loc_match = re.search(r"\bat\s+(.+)$", message, re.IGNORECASE)
            location = loc_match.group(1).strip() if loc_match else "City Center (unspecified)"
            args = {"description": message, "location": location}
            res = toolbox.execute("register_complaint", args)
            tool_logs.append(
                ToolExecutionLog(
                    tool_name="register_complaint", arguments=args, result=res
                )
            )
            reply = (
                f"Registered complaint **{res['id']}** under **{res['category']}** "
                f"(Priority: **{res['priority']}**, Department: {res['department']})."
            )
            return AgentChatResponse(
                reply=reply, tool_calls=tool_logs, used_llm=False, model_used="tool-router"
            )

        # 3. Similar complaints intent
        if "similar" in lower:
            args = {"query_text": message, "top_k": 3}
            res = toolbox.execute("find_similar_complaints", args)
            tool_logs.append(
                ToolExecutionLog(
                    tool_name="find_similar_complaints", arguments=args, result=res
                )
            )
            if not res:
                reply = "No similar past complaints were found in the FAISS index."
            else:
                lines = [
                    f"- **{item['complaint_id']}** ({item['category']}, {item['status']}, similarity {item['similarity_score']}): {item['title']} at {item['location']}"
                    for item in res
                ]
                reply = "Similar complaints found:\n" + "\n".join(lines)
            return AgentChatResponse(
                reply=reply, tool_calls=tool_logs, used_llm=False, model_used="tool-router"
            )

        # 4. Guidelines / SOP / SLA intent
        if any(w in lower for w in ("guideline", "sop", "sla", "resolve", "how to", "policy", "department")):
            args = {"issue_description": message, "top_k": 2}
            res = toolbox.execute("get_resolution_guidelines", args)
            tool_logs.append(
                ToolExecutionLog(
                    tool_name="get_resolution_guidelines", arguments=args, result=res
                )
            )
            if not res:
                reply = "No matching guidelines found in the knowledge base."
            else:
                top = res[0]
                reply = f"**{top['section']}** (match score {top['score']}):\n\n{top['content']}"
            return AgentChatResponse(
                reply=reply, tool_calls=tool_logs, used_llm=False, model_used="tool-router"
            )

        # 5. Default: Search complaints
        matched_cat = next((c for c in CATEGORIES if c.lower().split()[0] in lower), "")
        args = {"query": "" if matched_cat else message, "category": matched_cat, "limit": 8}
        res = toolbox.execute("search_complaints", args)
        tool_logs.append(
            ToolExecutionLog(tool_name="search_complaints", arguments=args, result=res)
        )
        if not res and matched_cat == "":
            # Fall back to listing recent complaints + guidelines
            recent = toolbox.execute("search_complaints", {"limit": 5})
            tool_logs.append(
                ToolExecutionLog(
                    tool_name="search_complaints", arguments={"limit": 5}, result=recent
                )
            )
            res = recent
        if not res:
            reply = "No matching complaints found in the database yet."
        else:
            lines = [
                f"- **{r['id']}** [{r['category']} | {r['priority']} | {r['status']}]: {r['title']} ({r['location']})"
                for r in res
            ]
            reply = "Matching complaints:\n" + "\n".join(lines)
        return AgentChatResponse(
            reply=reply, tool_calls=tool_logs, used_llm=False, model_used="tool-router"
        )
