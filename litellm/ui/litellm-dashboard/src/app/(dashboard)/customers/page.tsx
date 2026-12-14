"use client";

import { useMemo, useState } from "react";
import { useTranslation } from "react-i18next";
import { Building2, Plus } from "lucide-react";
import { parseAsString, useQueryState } from "nuqs";
import { queryOptions, skipToken, useQuery } from "@tanstack/react-query";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { overviewTotals } from "@/app/(dashboard)/usage/_components/components/overview/overviewData";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { CustomerUsageDatePicker, CustomerUsageStats } from "./_components/CustomerUsageSummary";
import { DataTablePagination, useUrlTableState } from "@/components/shared/DataTable";
import { ErrorState } from "@/components/shared/ErrorState";
import { PageContent } from "@/components/shared/Page";
import { PageHeader, PageHeaderTitle, PageHeaderDescription } from "@/components/shared/PageHeader";
import { isProxyAdminRole } from "@/utils/roles";
import CreateCustomerDialog from "./_components/CreateCustomerDialog";
import CustomerDetail from "./_components/CustomerDetail";
import CustomerEntityBudgetDialog from "./_components/CustomerEntityBudgetDialog";
import CustomerOrganizationsTable from "./_components/CustomerOrganizationsTable";
import {
  CUSTOMER_ORGANIZATION_TABLE,
  customerOrganizationsCall,
  customerOrganizationsUsageCall,
  customerOrganizationRows,
  sortCustomerOrganizations,
} from "./_components/customerOrganizations";
import { mergeCustomerActivityPages } from "./_components/customerUsageData";
import { customerUsageTotals } from "./_components/customerUsageTotals";
import { calendarDate, customerPresetRange, useCustomerUsageRange } from "./_components/customerUsageRange";

const EMPTY_USAGE = mergeCustomerActivityPages([]);

export default function CustomersPage() {
  const [selectedId, setSelectedId] = useQueryState("id", parseAsString);
  if (selectedId) return <CustomerDetail customerId={selectedId} onBack={() => void setSelectedId(null)} />;
  return <CustomerOrganizations />;
}

function CustomerOrganizations() {
  const { t } = useTranslation();
  const { accessToken, userId, userRole, isViewOnly, isLoading } = useAuthorized();
  const authenticatedAdmin = Boolean(accessToken && isProxyAdminRole(userRole) && !isLoading);
  const canManage = authenticatedAdmin && !isViewOnly;
  const [createOpen, setCreateOpen] = useState(false);
  const [editingOrganizationId, setEditingOrganizationId] = useState<string | null>(null);
  const { dateValue, onDateChange, preset } = useCustomerUsageRange();
  const { search, setSearch, sorting, onSortingChange, pagination, onPaginationChange } =
    useUrlTableState(CUSTOMER_ORGANIZATION_TABLE);
  const organizations = useQuery({
    queryKey: ["customer-organizations", userId],
    queryFn: accessToken ? ({ signal }) => customerOrganizationsCall(accessToken, signal) : skipToken,
  });
  const ids = useMemo(
    () => organizations.data?.map((organization) => organization.customer_org_id).sort(),
    [organizations.data],
  );
  const startDate = calendarDate(dateValue.from);
  const endDate = calendarDate(dateValue.to);
  const month = customerPresetRange("month");
  const monthStartDate = calendarDate(month.from);
  const monthEndDate = calendarDate(month.to);
  const usageRequest = (from: string, to: string) =>
    queryOptions({
      queryKey: ["customer-organizations", "usage", userId, ids, from, to],
      queryFn:
        accessToken && ids
          ? ({ signal }: { signal: AbortSignal }) => {
              const request = { accessToken, ids, startDate: from, endDate: to, signal };
              return customerOrganizationsUsageCall(request);
            }
          : skipToken,
    });
  const usage = useQuery(usageRequest(startDate, endDate));
  const monthlyUsage = useQuery(usageRequest(monthStartDate, monthEndDate));
  const rows = useMemo(
    () => customerOrganizationRows(organizations.data ?? [], monthlyUsage.data ?? EMPTY_USAGE),
    [organizations.data, monthlyUsage.data],
  );
  const sorted = useMemo(() => sortCustomerOrganizations(rows, search, sorting), [rows, search, sorting]);
  const lastPage = Math.max(0, Math.ceil(sorted.length / pagination.pageSize) - 1);
  const page = Math.min(pagination.pageIndex, lastPage);
  const start = page * pagination.pageSize;
  const loading = organizations.isPending || monthlyUsage.isPending || usage.isPending;
  const activity = usage.data ?? EMPTY_USAGE;
  const totals = useMemo(() => overviewTotals(activity.metadata, null), [activity]);
  const usageTotals = useMemo(() => (usage.data ? customerUsageTotals(usage.data.results) : null), [usage.data]);

  const onCreated = () => {
    setSearch("");
    onSortingChange([CUSTOMER_ORGANIZATION_TABLE.defaultSort]);
    void organizations.refetch();
  };

  return (
    <div className="mx-auto flex w-full max-w-[1872px] flex-col gap-6">
      <PageHeader
        aside={<CustomerUsageDatePicker value={dateValue} onValueChange={onDateChange} presetShortLabel={preset} />}
      >
        <PageHeaderTitle>
          <Building2 />
          {t("customerPortal.list.title")}
        </PageHeaderTitle>
        <PageHeaderDescription>{t("customerPortal.list.description")}</PageHeaderDescription>
      </PageHeader>
      <PageContent>
        <section className="space-y-3" aria-label={t("customerPortal.list.overallUsage")}>
          <div className="flex flex-wrap items-end justify-between gap-3">
            <h2 className="pb-2.5 text-sm font-semibold">{t("customerPortal.list.overallUsage")}</h2>
          </div>
        </PageContent>
        <CreateCustomerDialog open={createOpen} onOpenChange={setCreateOpen} onCreated={onCreated} />
        {canManage && editingOrganizationId && (
          <CustomerEntityBudgetDialog
            key={editingOrganizationId}
            organizationId={editingOrganizationId}
            onClose={() => setEditingOrganizationId(null)}
          />
        </div>
      </PageContent>
      <CreateCustomerDialog open={createOpen} onOpenChange={setCreateOpen} onCreated={onCreated} />
      {canManage && editingOrganizationId && (
        <CustomerEntityBudgetDialog
          key={editingOrganizationId}
          organizationId={editingOrganizationId}
          onClose={() => setEditingOrganizationId(null)}
        />
      )}
    </div>
  );
}
