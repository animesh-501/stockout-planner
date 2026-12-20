# Commands
- Rebuild everything: python -m planner.make_data && python -m planner.run && python -m planner.build_page
- Run the tests: python -m pytest (must pass before any task is done)

# Rules
- All data is made up. Never add real company, employer or client data.
- web/planner.js must give the same answers as planner/inventory.py. tests/test_planner.py checks this.
- A forecast may only use sales from before its forecast date.
- Use US spelling in anything a reader sees.

# Done means
- Tests pass, output/index.html is rebuilt, and the page opens with no errors.
- Show me the test output, not just "tests pass".
