# Dispatch

Assigns the nearest free, qualified staff to reports, and queues the reports that are still short of staff.
Needs Node 22.18 or newer. There is nothing to build.

```
node cli.ts staff examples/staff.json
node cli.ts report examples/reports.json
node cli.ts queue
node cli.ts complete rep-001
```

Run `node cli.ts` to see all the commands.
Everything is saved in `data/state.json`.

## Adding to it

- **Staff:** pass new or changed staff to `node cli.ts staff <file>`. Existing ids are updated, and busy people keep their report.
- **Availability:** only staff whose `status` is `liber` are assigned. `shift` is ignored.
- **Missing skills:** staff without a `skills` key get the ones listed for their department in `config/department-skills.json`. They are filled in when the staff file is loaded, so load it again after changing the defaults.
- **Skills and departments:** these are plain strings, so use new ones in the staff and requirements JSON.
- **Report types:** add a key to `config/requirements.json`. Staff need all of `skills`, and one of `departments` (an empty list means any).
- **Escalations:** if a word in the description starts with one of the `keywords`, the escalation's `skills` and `departments` replace the normal ones. Accents and case are ignored.
- **One report:** `required_skills` and `required_departments` in the report override the config.

## Order of service

1. Reports that arrived with `has_concurrency: true`
2. Reports tagged by the dispatcher because they share a free candidate with another report
3. Within each group, highest `severity`, then oldest
