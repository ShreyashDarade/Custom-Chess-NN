import { MutationCache, QueryCache, QueryClient } from "@tanstack/react-query";
import { errorMessage, isApiError } from "@/api/client";

declare module "@tanstack/react-query" {
  interface Register {
    queryMeta: { silent?: boolean; errorTitle?: string };
    mutationMeta: { silent?: boolean; errorTitle?: string };
  }
}

type Notify = (title: string, message?: string) => void;

/** Query client whose failures surface as toasts unless a query/mutation opts out with meta.silent. */
export function createQueryClient(notifyError: Notify): QueryClient {
  return new QueryClient({
    queryCache: new QueryCache({
      onError: (error, query) => {
        // Background refetch failures of data already on screen get a toast; first loads show inline states.
        if (query.meta?.silent || query.state.data === undefined) return;
        notifyError(query.meta?.errorTitle ?? "Couldn't refresh data", errorMessage(error));
      },
    }),
    mutationCache: new MutationCache({
      onError: (error, _vars, _ctx, mutation) => {
        if (mutation.meta?.silent) return;
        notifyError(mutation.meta?.errorTitle ?? "Action failed", errorMessage(error));
      },
    }),
    defaultOptions: {
      queries: {
        staleTime: 10_000,
        refetchOnWindowFocus: false,
        retry: (count, err) => {
          if (isApiError(err) && err.status >= 400 && err.status < 500) return false;
          return count < 2;
        },
      },
      mutations: { retry: false },
    },
  });
}
