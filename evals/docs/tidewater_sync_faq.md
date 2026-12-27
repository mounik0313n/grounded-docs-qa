# Tidewater Sync: Product FAQ

Tidewater Sync is a fictional file synchronisation product invented for testing grounded-docs-qa.

## Plans and pricing

Tidewater Sync has three plans. The Starter plan is free and includes 5 GB of storage for one user. The Team plan costs 9 US dollars per user per month, billed annually, and includes 1 TB of pooled storage per user. The Enterprise plan is priced by contract and adds single sign-on, audit logs and a dedicated support manager.

## Single sign-on

Single sign-on (SSO) with SAML 2.0 and OpenID Connect is available on the Enterprise plan only. SCIM user provisioning is included with SSO. Okta, Microsoft Entra ID and Google Workspace are tested identity providers.

## File versions and recovery

Tidewater Sync keeps previous versions of every file. Starter keeps versions for 30 days, Team keeps them for 180 days and Enterprise keeps them for 365 days. Deleted files go to the recycle bin and can be restored by the owner until the version retention period ends.

## Offline access

Files marked "Available offline" in the desktop app are stored locally and can be edited without a connection. Changes upload automatically when the device reconnects. If two people edit the same file offline, Tidewater Sync keeps both copies and names the second one with the editor's name and the date.

## Service level agreement

The Enterprise plan includes a 99.9% monthly uptime commitment. If uptime falls below that level, customers receive a service credit of 10% of the monthly fee for each full 0.1% below the target, up to 50% of the monthly fee. Starter and Team plans have no uptime commitment.

## Data residency

Enterprise customers can choose to store data in the EU (Frankfurt) or the US (Oregon) region. Data stays in the chosen region at rest. Starter and Team data is stored in the US region.
