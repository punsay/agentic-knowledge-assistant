from mcp.server.fastmcp import FastMCP


mcp = FastMCP("Nexora Company Services")


# Fictional employee data for our POC
EMPLOYEES = {
    "EMP001": {
        "name": "Aarav Sharma",
        "department": "Engineering",
        "designation": "Software Engineer",
        "location": "Delhi",
        "annual_leave_entitlement": 24,
        "annual_leave_used": 8,
    },
    "EMP002": {
        "name": "Priya Mehta",
        "department": "Human Resources",
        "designation": "HR Manager",
        "location": "Mumbai",
        "annual_leave_entitlement": 24,
        "annual_leave_used": 12,
    },
}


@mcp.tool()
def get_employee_details(employee_id: str) -> dict:
    """Get employee name, department, designation and location
    using the employee ID.
    """

    employee_id = employee_id.strip().upper()

    employee = EMPLOYEES.get(employee_id)

    if employee is None:
        return {
            "found": False,
            "message": "Employee not found",
            "employee_id": employee_id,
        }

    return {
        "found": True,
        "employee_id": employee_id,
        "name": employee["name"],
        "department": employee["department"],
        "designation": employee["designation"],
        "location": employee["location"],
    }


@mcp.tool()
def get_leave_balance(employee_id: str) -> dict:
    """Get an employee's annual leave entitlement,
    used leave and remaining leave balance.
    """

    employee_id = employee_id.strip().upper()

    employee = EMPLOYEES.get(employee_id)

    if employee is None:
        return {
            "found": False,
            "message": "Employee not found",
            "employee_id": employee_id,
        }

    entitlement = employee["annual_leave_entitlement"]
    used = employee["annual_leave_used"]
    remaining = entitlement - used

    return {
        "found": True,
        "employee_id": employee_id,
        "annual_leave_entitlement": entitlement,
        "annual_leave_used": used,
        "annual_leave_remaining": remaining,
    }


if __name__ == "__main__":
    mcp.run(transport="stdio")
