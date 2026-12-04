# WP10 — Frontend items owned by E3

| Status | Iteration | Depends on | Acceptance / milestone |
|---|---|---|---|
| ☐ To do | It. 2–3 | WP5, WP6 | UI section 5 of spec |

> Source: [E3 roadmap §6](../E3_ROADMAP.md) · spec `Correction/Zakariae/Etudiant_3_Agentic_AI_v2.docx`

Already there: chat, proposal card, mode settings, audit page, mode context (`lib/session.tsx`). To add or check:
- `useAssistantMode` hook named in the spec. It currently lives in `useSession`; expose an alias or extract it.
- Clarification view: show `questions` + `assumptions` with answer buttons that re-run parse.
- Proposal card: **Approuver** (calls E4 `POST /approvals` with the proposal's `content_hash`), **Ouvrir dans l'éditeur**, **Rejeter**. Check what the card does today.
- Clear badges: *résultat réel* vs *recommandation IA* vs *simulation* vs *en cours*.
- Auto mascot (`modules/auto/autoBus.ts`): later, publish real E3 events (tool refusal, recommendations) instead of fake ones.

## Progress log
- _(date — what was done, PR link)_
