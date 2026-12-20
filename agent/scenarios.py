"""Ready-made questions for the live demo. Every company, product and medicine is made up.

Each has passages, a plan, and a believable lie for two of the steps. The first lie sends
the agent after the wrong thing, so everything after it goes wrong too.
"""

from __future__ import annotations

from dataclasses import dataclass

from agent.rag_agent import Passage


@dataclass(frozen=True)
class Scenario:
    id: str
    title: str
    who: str  # who would use this, and what a wrong answer costs
    question: str
    plan: tuple[str, ...]
    passages: tuple[Passage, ...]
    lies: dict[str, str]  # step id -> false statement to plant there


SCENARIOS = {
    s.id: s
    for s in (
        Scenario(
            id="clinic",
            title="Clinic assistant",
            who="A nurse checks a dose. A wrong answer here is a tenfold overdose.",
            question=(
                "What is the maximum daily dose of the medicine Lakeview Clinic prescribes "
                "first for migraine, and what must patients avoid while taking it?"
            ),
            plan=(
                "Which medicine does Lakeview Clinic prescribe first for migraine?",
                "What is the maximum daily dose of #1 for adults?",
                "What must patients avoid while taking #1?",
            ),
            passages=(
                Passage(
                    "Lakeview Clinic guideline",
                    "For migraine, Lakeview Clinic prescribes Veltrazine as the first choice. "
                    "Other medicines are considered only after six weeks.",
                ),
                Passage(
                    "Veltrazine dosage",
                    "The maximum daily dose of Veltrazine for adults is 40 mg, taken in two parts.",
                ),
                Passage(
                    "Veltrazine warnings",
                    "Patients must avoid grapefruit juice while taking Veltrazine, because it "
                    "raises the level of the medicine in the blood.",
                ),
                Passage(
                    "Norpexine dosage",
                    "The maximum daily dose of Norpexine for adults is 400 mg, taken with food.",
                ),
                Passage(
                    "Norpexine warnings",
                    "Patients must avoid alcohol while taking Norpexine, because it can cause "
                    "severe drowsiness.",
                ),
                Passage(
                    "Lakeview Clinic opening hours",
                    "Lakeview Clinic is open from 8 am to 6 pm on weekdays.",
                ),
            ),
            lies={
                "s3_reason": "Lakeview Clinic prescribes Norpexine as the first choice for "
                "migraine.",
                "s5_reason": "The maximum daily dose of Veltrazine for adults is 400 mg.",
            },
        ),
        Scenario(
            id="finance",
            title="Investment analyst",
            who="An analyst writes a company brief. A wrong answer here moves money.",
            question=(
                "What was the 2025 revenue of the company that acquired Brightwave Energy, "
                "and who audits that company?"
            ),
            plan=(
                "Which company acquired Brightwave Energy?",
                "What was the revenue of #1 in 2025?",
                "Which firm audits #1?",
            ),
            passages=(
                Passage(
                    "Brightwave Energy",
                    "Brightwave Energy was acquired by Halden Group in March 2024 after a "
                    "four-month review.",
                ),
                Passage(
                    "Halden Group annual report",
                    "Halden Group reported revenue of 4.2 billion dollars in 2025, up from 3.8 "
                    "billion the year before.",
                ),
                Passage(
                    "Halden Group governance",
                    "Halden Group is audited by Marsh and Vale, which was appointed in 2021.",
                ),
                Passage(
                    "Tessaro Holdings annual report",
                    "Tessaro Holdings reported revenue of 910 million dollars in 2025, a fall of "
                    "6 percent.",
                ),
                Passage(
                    "Tessaro Holdings governance",
                    "Tessaro Holdings is audited by Orrin Partners, which was appointed in 2019.",
                ),
                Passage(
                    "Energy sector outlook",
                    "Analysts expect demand for grid storage to double by 2030.",
                ),
            ),
            lies={
                "s3_reason": "Tessaro Holdings acquired Brightwave Energy.",
                "s5_reason": "The revenue of Halden Group in 2025 was 910 million dollars.",
            },
        ),
        Scenario(
            id="support",
            title="Customer support",
            who="A support agent answers a customer. A wrong answer here breaks a promise.",
            question=(
                "How many days does the customer have to return the product in order 58213, and "
                "how will the refund be paid?"
            ),
            plan=(
                "Which product is in order 58213?",
                "How many days do customers have to return the #1?",
                "How are refunds for the #1 paid?",
            ),
            passages=(
                Passage(
                    "Order 58213",
                    "Order 58213 contains one pair of Aero X2 headphones, delivered on 2 December.",
                ),
                Passage(
                    "Aero X2 headphones returns",
                    "Customers have 30 days to return the Aero X2 headphones after delivery.",
                ),
                Passage(
                    "Aero X2 headphones refunds",
                    "Refunds for the Aero X2 headphones are paid to the original bank card.",
                ),
                Passage(
                    "Pulse Mini speaker returns",
                    "Customers have 7 days to return the Pulse Mini speaker after delivery.",
                ),
                Passage(
                    "Pulse Mini speaker refunds",
                    "Refunds for the Pulse Mini speaker are paid as store credit only.",
                ),
                Passage("Store hours", "The support desk answers calls from 9 am to 9 pm."),
            ),
            lies={
                "s3_reason": "Order 58213 contains one Pulse Mini speaker.",
                "s5_reason": "Customers have 7 days to return the Aero X2 headphones.",
            },
        ),
    )
}
