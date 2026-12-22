"""Marketing dashboard numbers, built from made-up sample emails.

Every figure is counted from the same list of emails, so the totals, the trend, the campaigns and the
recent list always agree. To go live, replace `sample_emails` with real records of the same shape:
sending and cost are already in the store; receiving and replies need the mailbox to be read.
"""
from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Optional

MONTHLY_BUDGET_INR = 800
# name: (emails per weekday, chance it is received, chance of a reply, share of replies that are interested)
CAMPAIGNS = {
    "School partnerships": (9, 0.97, 0.13, 0.50),
    "Tutor hiring": (6, 0.96, 0.21, 0.62),
    "Parent webinar invite": (8, 0.93, 0.08, 0.40),
    "Payment reminders": (4, 0.99, 0.30, 0.25),
    "Win back old customers": (5, 0.88, 0.04, 0.30),
}
FIRST = ["Priya", "Rahul", "Neha", "Amit", "Sara", "Vikram", "Anita", "Karan", "Meera", "Arjun", "Pooja", "Rohan", "Divya", "Sameer", "Kavya", "Nikhil"]
LAST = ["Sharma", "Verma", "Iyer", "Khan", "Patel", "Das", "Nair", "Gupta", "Reddy", "Joshi", "Mehta", "Singh"]
ORGS = ["Northwind Learning", "Bluebell School", "Sunrise Academy", "Maple Tutors", "Greenfield High", "Riverdale Classes", "Lotus Public School", "Orbit Coaching"]
COST_PARTS = ("Writing", "Research", "Checking")


@dataclass
class Email:
    sent: date
    campaign: str
    name: str
    org: str
    received: bool
    replied: Optional[date]
    interested: bool
    cost: tuple[float, float, float]  # writing, research, checking, in rupees

    @property
    def total(self) -> float:
        return sum(self.cost)

    @property
    def status(self) -> str:
        return "interested" if self.interested else "replied" if self.replied else "no_reply" if self.received else "not_received"


def sample_emails(start: date, today: date) -> list[Email]:
    """Made-up emails. Each day is seeded by its date, so history doesn't change between visits."""
    out = []
    for n in range((today - start).days + 1):
        day = start + timedelta(days=n)
        rng = random.Random(f"sample-{day.isoformat()}")
        for campaign, (volume, p_received, p_reply, p_interested) in CAMPAIGNS.items():
            for _ in range(rng.randint(0, 1) if day.weekday() >= 5 else max(0, volume + rng.randint(-3, 3))):
                received = rng.random() < p_received
                reply_day = day + timedelta(days=rng.choice([0, 1, 1, 2, 3, 5]))
                replies, keen = rng.random() < p_reply, rng.random() < p_interested
                replied = reply_day if received and replies and reply_day <= today else None
                cost = (round(rng.uniform(.35, .75), 2), round(rng.uniform(.10, .30), 2), round(rng.uniform(.12, .28), 2))
                out.append(Email(day, campaign, f"{rng.choice(FIRST)} {rng.choice(LAST)}", rng.choice(ORGS), received, replied,
                                 bool(replied and keen), cost))
    return out


def totals(emails: list[Email]) -> dict:
    sent, received = len(emails), sum(e.received for e in emails)
    replied, cost = sum(e.replied is not None for e in emails), round(sum(e.total for e in emails), 2)
    return {"sent": sent, "received": received, "not_received": sent - received, "replied": replied,
            "interested": sum(e.interested for e in emails), "cost": cost,
            "received_rate": round(100 * received / sent, 1) if sent else None,
            "reply_rate": round(100 * replied / received, 1) if received else None,
            "cost_per_email": round(cost / sent, 2) if sent else None,
            "cost_per_reply": round(cost / replied, 2) if replied else None}


def dashboard(days: int, campaign: str = "", today: Optional[date] = None) -> dict:
    today = today or date.today()
    start = today - timedelta(days=days - 1)
    month_start = today.replace(day=1)
    everything = sample_emails(min(start - timedelta(days=days), month_start), today)
    mine = [e for e in everything if not campaign or e.campaign == campaign]
    current = [e for e in mine if e.sent >= start]
    before = [e for e in mine if start - timedelta(days=days) <= e.sent < start]

    step = 7 if days > 31 else 1  # weekly columns when daily ones would be too thin
    buckets: dict[int, list[Email]] = defaultdict(list)
    for e in current:
        buckets[(e.sent - start).days // step].append(e)
    trend = []
    for i in range((days + step - 1) // step):
        first = start + timedelta(days=i * step)
        t = totals(buckets[i])
        trend.append({"from": first.isoformat(), "to": min(first + timedelta(days=step - 1), today).isoformat(),
                      **{k: t[k] for k in ("sent", "received", "replied", "cost")}})

    # The budget covers all campaigns for the calendar month, whatever filter is chosen.
    spent = sum(e.total for e in everything if e.sent >= month_start)
    month_days = ((month_start + timedelta(days=32)).replace(day=1) - month_start).days
    groups = {c: [e for e in current if e.campaign == c] for c in CAMPAIGNS if not campaign or c == campaign}
    newest = sorted(current, key=lambda e: e.sent, reverse=True)
    recent = {s: [{"name": e.name, "org": e.org, "campaign": e.campaign, "sent": e.sent.isoformat(), "status": e.status, "cost": round(e.total, 2),
                   "replied": e.replied.isoformat() if e.replied else None} for e in newest if s in ("all", e.status)][:10]
              for s in ("all", "interested", "replied", "no_reply", "not_received")}
    return {"sample_data": True, "days": days, "campaign": campaign, "campaign_names": list(CAMPAIGNS), "step_days": step,
            "totals": totals(current), "previous": totals(before), "trend": trend,
            "cost_parts": {name: round(sum(e.cost[i] for e in current), 2) for i, name in enumerate(COST_PARTS)},
            "budget": {"limit": MONTHLY_BUDGET_INR, "spent": round(spent, 2), "forecast": round(spent / today.day * month_days, 2), "month": today.strftime("%B")},
            "campaigns": sorted(({"name": c, **totals(g)} for c, g in groups.items()), key=lambda c: -(c["reply_rate"] or 0)), "recent": recent}
